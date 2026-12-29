"""Stratify forecast nonnegativity errors by AquaCrop days after planting.

The strata are DAP intervals, not observed phenological stages. Forecast
windows overlap, so point counts are descriptive rather than independent N.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from cropfusion.data.dataset import SequenceStore
from cropfusion.data.normalization import FeatureNormalizer
from cropfusion.training import load_checkpoint, resolve_device, to_device
from scripts.evaluate_supplemental import NONNEGATIVE, make_loader


DAP_BOUNDS = (30.0, 60.0, 90.0, 120.0)
DAP_LABELS = ("0-30", "31-60", "61-90", "91-120", ">120")


def add_values(acc: dict, key: tuple, magnitudes: np.ndarray) -> None:
    row = acc[key]
    row["n"] += int(magnitudes.size)
    positive = magnitudes[magnitudes > 0]
    row["violations"] += int(positive.size)
    if positive.size:
        row["parts"].append(positive.astype(np.float32))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--external-processed-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    outdir = Path(args.output_dir)
    if (outdir / "manifest.json").exists():
        raise FileExistsError(outdir / "manifest.json")
    device = resolve_device("auto")
    model, checkpoint = load_checkpoint(Path(args.checkpoint), device)
    cfg, schema = checkpoint["config"], checkpoint["schema"]
    if "aquacrop" not in schema or "dap" not in schema["aquacrop"]:
        raise ValueError("AquaCrop DAP is required for DAP-stratified analysis")
    normalizer = FeatureNormalizer.load(Path(args.checkpoint).parent / "normalizer.json")
    store = SequenceStore(args.external_processed_dir, cfg["data"].get("cache_size", 8))
    records = [record for record in store.records if int(record["year"]) in (2023, 2024, 2025)]
    year_by_sequence = {record["sequence_id"]: int(record["year"]) for record in records}
    loader = make_loader(cfg, store, records, normalizer)
    features = [(domain, feature, schema[domain].index(feature))
                for domain, names in schema.items() if domain in NONNEGATIVE
                for feature in names if feature in NONNEGATIVE[domain]]
    acc = defaultdict(lambda: {"n": 0, "violations": 0, "parts": []})
    target_positive = defaultdict(list)
    target_drop = defaultdict(lambda: {"n": 0, "declines": 0, "parts": []})
    model.eval()
    with torch.no_grad():
        for raw in loader:
            output = model(to_device(raw, device))
            truth_aqua = normalizer.inverse("aquacrop", raw["aquacrop_future"].numpy())
            dap_idx = schema["aquacrop"].index("dap")
            dap = truth_aqua[..., dap_idx]
            dap_valid = raw["aquacrop_future_mask"].numpy()[..., dap_idx].astype(bool)
            bands = np.digitize(dap, DAP_BOUNDS, right=True)
            years = np.asarray([year_by_sequence[x] for x in raw["sequence_id"]])
            preds = {domain: normalizer.inverse(domain, output[domain].detach().cpu().numpy())
                     for domain in {x[0] for x in features}}
            truths = {domain: normalizer.inverse(domain, raw[f"{domain}_future"].numpy())
                      for domain in preds}
            for domain, feature, index in features:
                pred = preds[domain][..., index]
                truth = truths[domain][..., index]
                valid = raw[f"{domain}_future_mask"].numpy()[..., index].astype(bool)
                valid &= dap_valid & np.isfinite(pred) & np.isfinite(truth) & (dap >= 0)
                if not valid.any():
                    continue
                target_positive[(domain, feature)].append(truth[valid & (truth > 0)].astype(np.float32))
                magnitude = np.maximum(-pred, 0.0)
                for year in (2023, 2024, 2025):
                    year_valid = valid & (years[:, None] == year)
                    for band, label in enumerate(DAP_LABELS):
                        selected = magnitude[year_valid & (bands == band)]
                        if selected.size:
                            add_values(acc, (year, label, domain, feature), selected)
                if domain == "aquacrop" and feature in ("DryYield", "FreshYield"):
                    pair_valid = valid[:, :-1] & valid[:, 1:]
                    decreases = np.maximum(truth[:, :-1] - truth[:, 1:], 0.0)
                    row = target_drop[feature]
                    selected = decreases[pair_valid]
                    row["n"] += int(selected.size)
                    positive = selected[selected > 0]
                    row["declines"] += int(positive.size)
                    if positive.size:
                        row["parts"].append(positive.astype(np.float32))

    reference = {key: float(np.quantile(np.concatenate(parts), 0.95))
                 for key, parts in target_positive.items() if any(part.size for part in parts)}
    rows = []
    for (year, band, domain, feature), row in sorted(acc.items()):
        mags = np.concatenate(row["parts"]) if row["parts"] else np.empty(0)
        scale = reference.get((domain, feature), 0.0)
        rows.append({
            "year": year, "dap_band": band, "domain": domain, "feature": feature,
            "forecast_points": row["n"], "negative_points": row["violations"],
            "negative_rate": row["violations"] / row["n"],
            "magnitude_p50_native": float(np.quantile(mags, 0.5)) if mags.size else 0.0,
            "magnitude_p90_native": float(np.quantile(mags, 0.9)) if mags.size else 0.0,
            "magnitude_p99_native": float(np.quantile(mags, 0.99)) if mags.size else 0.0,
            "magnitude_max_native": float(mags.max()) if mags.size else 0.0,
            "target_p95_native": scale,
            "fraction_negative_gt_1pct_target_p95": float((mags > 0.01 * scale).sum() / row["n"]) if scale > 0 else 0.0,
            "fraction_negative_gt_5pct_target_p95": float((mags > 0.05 * scale).sum() / row["n"]) if scale > 0 else 0.0,
        })
    drop_rows = []
    for feature, row in sorted(target_drop.items()):
        mags = np.concatenate(row["parts"]) if row["parts"] else np.empty(0)
        drop_rows.append({
            "feature": feature, "forecast_pairs": row["n"], "decreasing_pairs": row["declines"],
            "decrease_rate": row["declines"] / row["n"] if row["n"] else 0.0,
            "decrease_p90_native": float(np.quantile(mags, 0.9)) if mags.size else 0.0,
            "decrease_max_native": float(mags.max()) if mags.size else 0.0,
        })
    if not rows or not drop_rows:
        raise RuntimeError("No valid forecast observations found")
    write_csv(outdir / "nonnegative_by_dap.csv", rows)
    write_csv(outdir / "yield_target_declines.csv", drop_rows)
    (outdir / "manifest.json").write_text(json.dumps({
        "checkpoint": args.checkpoint, "external_processed_dir": args.external_processed_dir,
        "years": [2023, 2024, 2025], "dap_bands": DAP_LABELS,
        "note": "DAP bands are phase proxies; overlapping forecast windows repeat physical days. Magnitudes retain source units."
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Physical diagnostics complete: {outdir}")


if __name__ == "__main__":
    main()
