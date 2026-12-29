"""External-year WOFOST diagnostics and paired nonnegative output projection.

Uses the frozen primary checkpoints. No model weights or simulator files change.
The projection acts on inverse-normalized output variables after inference; it
does not feed projected values into subsequent forecast windows.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from cropfusion.data.dataset import SequenceStore
from cropfusion.data.normalization import FeatureNormalizer
from cropfusion.training import load_checkpoint, resolve_device, to_device
from scripts.evaluate_supplemental import make_loader


YEARS = (2023, 2024, 2025)
DOMAINS = ("dssat", "wofost", "aquacrop")
WO_FEATURES = ("RFTRA", "SM_MEAN")
PROJECT = {"dssat": {"GWAD"}, "aquacrop": {"DryYield", "FreshYield", "YieldPot"}}
DAP_LABELS = ("0-30", "31-60", "61-90", "91-120", ">120")
IRR_LABELS = ("event_day", "post_1_3d", "pre_1_3d", "other")
STRESS_LABELS = ("RFTRA<=0.50", "0.50<RFTRA<=0.80", "0.80<RFTRA<=0.95", "RFTRA>0.95")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def date_int(value: str) -> int:
    return int(np.datetime64(value, "D").astype("int64"))


def load_inputs(records: list[dict], wofost_root: Path, dssat_root: Path):
    planting = {}
    irrigation = defaultdict(set)
    for year in YEARS:
        with (wofost_root / f"y{year}" / "ManagementManifest.csv").open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                planting[(year, int(row["TNUM"]))] = date_int(row["CROP_START_DATE"])
        jan1 = date_int(f"{year}-01-01")
        with (dssat_root / f"y{year}" / "Irrigation.csv").open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if float(row["IRVAL"]) > 0:
                    irrigation[(year, int(row["INUM"]))].add(jan1 + int(row["IDATE"][-3:]) - 1)
    by_sequence = {}
    for record in records:
        year = int(record["year"])
        tnum = int(record["treatment_id"])
        key = (year, tnum)
        if key not in planting:
            raise KeyError(f"Missing planting date: {key}")
        by_sequence[record["sequence_id"]] = (year, tnum, planting[key], sorted(irrigation[key]))
    return by_sequence


def irrigation_categories(dates: np.ndarray, events_by_row: list[list[int]]) -> np.ndarray:
    out = np.full(dates.shape, 3, dtype=np.int8)
    for i, events in enumerate(events_by_row):
        if not events:
            continue
        delta = dates[i, :, None] - np.asarray(events, dtype=np.int64)[None, :]
        event = (delta == 0).any(axis=1)
        post = ((delta >= 1) & (delta <= 3)).any(axis=1)
        pre = ((delta >= -3) & (delta <= -1)).any(axis=1)
        out[i, pre] = 2
        out[i, post] = 1
        out[i, event] = 0
    return out


def update(acc: dict, key: tuple, prediction: np.ndarray, truth: np.ndarray, selected: np.ndarray) -> None:
    if not selected.any():
        return
    p = prediction[selected].astype(np.float64)
    y = truth[selected].astype(np.float64)
    err = p - y
    row = acc[key]
    row["n"] += y.size
    row["abs"] += float(np.abs(err).sum())
    row["sq"] += float(np.square(err).sum())
    row["bias"] += float(err.sum())
    row["sum_y"] += float(y.sum())
    row["sum_y2"] += float(np.square(y).sum())
    row["negative_pred"] += int((p < 0).sum())
    row["negative_truth"] += int((y < 0).sum())


def new_row():
    return {"n": 0, "abs": 0.0, "sq": 0.0, "bias": 0.0,
            "sum_y": 0.0, "sum_y2": 0.0, "negative_pred": 0, "negative_truth": 0}


def finalize(row: dict) -> dict:
    n = row["n"]
    if not n:
        return {"n": 0, "mae": None, "rmse": None, "bias": None, "nrmse": None,
                "negative_pred": 0, "negative_truth": 0}
    variance_total = row["sum_y2"] - row["sum_y"] ** 2 / n
    return {"n": n, "mae": row["abs"] / n, "rmse": math.sqrt(row["sq"] / n),
            "bias": row["bias"] / n,
            "nrmse": math.sqrt(row["sq"] / variance_total) if variance_total > 0 else None,
            "negative_pred": row["negative_pred"], "negative_truth": row["negative_truth"]}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise RuntimeError(f"No output rows: {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--external-processed-dir", required=True)
    parser.add_argument("--wofost-data-root", required=True)
    parser.add_argument("--dssat-data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    outdir = Path(args.output_dir)
    if outdir.exists() and any(outdir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite: {outdir}")
    outdir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = Path(args.checkpoint)
    device = resolve_device("auto")
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    cfg, schema = checkpoint["config"], checkpoint["schema"]
    for domain in DOMAINS:
        if domain not in schema:
            raise ValueError(f"Missing domain: {domain}")
    for feature in WO_FEATURES:
        if feature not in schema["wofost"]:
            raise ValueError(f"Missing WOFOST feature: {feature}")
    for domain, names in PROJECT.items():
        if not names <= set(schema[domain]):
            raise ValueError(f"Missing projection targets for {domain}: {names - set(schema[domain])}")

    normalizer = FeatureNormalizer.load(checkpoint_path.parent / "normalizer.json")
    store = SequenceStore(args.external_processed_dir, cfg["data"].get("cache_size", 8))
    records = [r for r in store.records if int(r["year"]) in YEARS]
    by_sequence = load_inputs(records, Path(args.wofost_data_root), Path(args.dssat_data_root))
    loader = make_loader(cfg, store, records, normalizer)
    strata = defaultdict(new_row)
    comparison = defaultdict(new_row)
    full_metrics = defaultdict(new_row)
    model.eval()
    with torch.no_grad():
        for raw in loader:
            output = model(to_device(raw, device))
            dates = raw["dates"].numpy().astype(np.int64)
            metadata = [by_sequence[x] for x in raw["sequence_id"]]
            years = np.asarray([x[0] for x in metadata], dtype=np.int32)
            plant = np.asarray([x[2] for x in metadata], dtype=np.int64)
            dap = dates - plant[:, None]
            after_planting = dap >= 0
            dap_band = np.digitize(dap, (30, 60, 90, 120), right=True)
            irr_band = irrigation_categories(dates, [x[3] for x in metadata])
            pred = {domain: normalizer.inverse(domain, output[domain].detach().cpu().numpy())
                    for domain in DOMAINS}
            truth = {domain: normalizer.inverse(domain, raw[f"{domain}_future"].numpy())
                     for domain in DOMAINS}
            masks = {domain: raw[f"{domain}_future_mask"].numpy().astype(bool) for domain in DOMAINS}

            rf_idx = schema["wofost"].index("RFTRA")
            rf_truth = truth["wofost"][..., rf_idx]
            rf_valid = masks["wofost"][..., rf_idx] & np.isfinite(rf_truth)
            stress_band = np.digitize(rf_truth, (0.5, 0.8, 0.95), right=True)

            for domain in DOMAINS:
                for idx, feature in enumerate(schema[domain]):
                    p = pred[domain][..., idx]
                    y = truth[domain][..., idx]
                    valid = masks[domain][..., idx] & np.isfinite(p) & np.isfinite(y)
                    update(full_metrics, (domain, feature, "original"), p, y, valid)
                    projected = np.maximum(p, 0.0) if feature in PROJECT.get(domain, set()) else p
                    update(full_metrics, (domain, feature, "projected"), projected, y, valid)

                    if feature in PROJECT.get(domain, set()):
                        for scope, group in (("all", valid), ("post_sowing", valid & after_planting)):
                            for variant, values in (("original", p), ("projected", projected)):
                                update(comparison, (scope, "all_years", domain, feature, variant), values, y, group)
                        for year in YEARS:
                            selected = valid & after_planting & (years[:, None] == year)
                            for variant, values in (("original", p), ("projected", projected)):
                                update(comparison, ("post_sowing_year", str(year), domain, feature, variant),
                                       values, y, selected)
                        for band, label in enumerate(DAP_LABELS):
                            selected = valid & after_planting & (dap_band == band)
                            for variant, values in (("original", p), ("projected", projected)):
                                update(comparison, ("post_sowing_dap", label, domain, feature, variant),
                                       values, y, selected)

                    if domain != "wofost" or feature not in WO_FEATURES:
                        continue
                    post_valid = valid & after_planting
                    update(strata, ("overall", "all", feature), p, y, post_valid)
                    for year in YEARS:
                        update(strata, ("year", str(year), feature), p, y,
                               post_valid & (years[:, None] == year))
                    for band, label in enumerate(DAP_LABELS):
                        update(strata, ("dap", label, feature), p, y, post_valid & (dap_band == band))
                    for band, label in enumerate(IRR_LABELS):
                        update(strata, ("irrigation", label, feature), p, y, post_valid & (irr_band == band))
                    for band, label in enumerate(STRESS_LABELS):
                        update(strata, ("stress", label, feature), p, y,
                               post_valid & rf_valid & (stress_band == band))
                    for d, dlabel in enumerate(DAP_LABELS):
                        for i, ilabel in enumerate(IRR_LABELS[:3]):
                            update(strata, ("dap_x_irrigation", f"{dlabel}|{ilabel}", feature), p, y,
                                   post_valid & (dap_band == d) & (irr_band == i))

    strata_rows = [{"group": group, "level": level, "feature": feature, "unit":
                    "dimensionless" if feature == "RFTRA" else "cm3/cm3", **finalize(values)}
                   for (group, level, feature), values in sorted(strata.items())]
    comparison_rows = [{"scope": scope, "level": level, "domain": domain,
                        "feature": feature, "variant": variant, **finalize(values)}
                       for (scope, level, domain, feature, variant), values in sorted(comparison.items())]
    metric_rows = [{"domain": domain, "feature": feature, "variant": variant, **finalize(values)}
                   for (domain, feature, variant), values in sorted(full_metrics.items())]
    macro_rows = []
    for variant in ("original", "projected"):
        domain_scores = []
        for domain in DOMAINS:
            scores = [row["nrmse"] for row in metric_rows if row["domain"] == domain
                      and row["variant"] == variant and row["nrmse"] is not None]
            domain_score = float(np.mean(scores))
            domain_scores.append(domain_score)
            macro_rows.append({"variant": variant, "domain": domain,
                               "valid_variables": len(scores), "mean_nrmse": domain_score})
        macro_rows.append({"variant": variant, "domain": "equal_domain_mean",
                           "valid_variables": sum(row["valid_variables"] for row in macro_rows[-3:]),
                           "mean_nrmse": float(np.mean(domain_scores))})

    write_csv(outdir / "wofost_strata.csv", strata_rows)
    write_csv(outdir / "projection_by_variable.csv", comparison_rows)
    write_csv(outdir / "projection_all_metrics.csv", metric_rows)
    write_csv(outdir / "projection_macro.csv", macro_rows)
    (outdir / "manifest.json").write_text(json.dumps({
        "status": "complete", "checkpoint": str(checkpoint_path), "checkpoint_sha256": sha256(checkpoint_path),
        "external_processed_dir": args.external_processed_dir, "years": YEARS,
        "wofost_data_root": args.wofost_data_root, "dssat_data_root": args.dssat_data_root,
        "projection": {domain: sorted(names) for domain, names in PROJECT.items()},
        "projection_timing": "inverse-standardized predictions after inference; no feedback or retraining",
        "planting_source": "WOFOST ManagementManifest.csv per treatment; pre-sowing dates excluded from WOFOST strata and post-sowing comparisons",
        "irrigation_source": "DSSAT Irrigation.csv positive IRVAL, physical year plus IDATE day of year",
        "irrigation_categories": "event day; otherwise 1-3 days after; otherwise 1-3 days before; otherwise other",
        "stress_categories": "grouped by simulator truth RFTRA, for diagnostic analysis only; SM_MEAN stress strata require a valid RFTRA truth",
        "dap_categories": DAP_LABELS,
        "native_units": {"RFTRA": "dimensionless", "SM_MEAN": "cm3/cm3", "GWAD": "kg/ha", "DryYield": "tonne/ha"},
        "metric_definition": "RMSE divided by target population standard deviation within the reported set; equal-domain mean matches the existing project evaluator",
    }, indent=2), encoding="utf-8")
    print(f"Completed: {outdir}")
    for row in macro_rows:
        print(row)


if __name__ == "__main__":
    main()
