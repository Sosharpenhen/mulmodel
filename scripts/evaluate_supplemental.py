from __future__ import annotations

import argparse
import csv
import json
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from cropfusion.data.dataset import SequenceStore, WindowDataset, split_sequence_records
from cropfusion.data.normalization import FeatureNormalizer
from cropfusion.evaluation import evaluate_model, save_metrics
from cropfusion.training import load_checkpoint, resolve_device, to_device


DOMAINS = ("dssat", "wofost", "aquacrop")
NONNEGATIVE = {
    "dssat": {"LAID", "LWAD", "SWAD", "GWAD", "RWAD", "CWAD", "HIAD", "RDPD"},
    "wofost": {"TAGP", "TWSO", "TWST", "TWLV", "TWRT", "DMI", "LAI", "GASS"},
    "aquacrop": {
        "gdd", "gdd_cum", "z_root", "canopy_cover", "canopy_cover_ns",
        "biomass", "biomass_ns", "harvest_index", "harvest_index_adj",
        "DryYield", "FreshYield", "YieldPot",
    },
}
MONOTONIC = {"aquacrop": {"gdd_cum", "z_root"}}
WATER_NAMES = (
    "water_flux__Wr", "water_flux__Infl", "water_flux__CR", "water_flux__GwIn",
    "water_flux__Runoff", "water_flux__DeepPerc", "water_flux__TileDrain",
    "water_flux__Es", "water_flux__Tr",
)


def make_loader(cfg: dict, store: SequenceStore, records: list[dict], normalizer) -> DataLoader:
    dataset = WindowDataset(
        store,
        records,
        normalizer,
        cfg["data"]["history_length"],
        cfg["data"]["forecast_horizon"],
        cfg["data"].get("stride", 1),
        cfg["data"].get("min_crop_observed", 0.05),
    )
    return DataLoader(
        dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=cfg["training"].get("num_workers", 0),
        pin_memory=cfg["training"].get("pin_memory", False),
        drop_last=False,
    )


def compatible_schema(store_schema: dict[str, list[str]], checkpoint_schema: dict[str, list[str]]) -> bool:
    return all(store_schema.get(key) == names for key, names in checkpoint_schema.items())


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def predictive_rows(scenario: str, metrics: dict, sequences: int, windows: int) -> list[dict]:
    rows = []
    for domain in DOMAINS:
        if domain in metrics:
            rows.append(
                {
                    "scenario": scenario,
                    "domain": domain,
                    "sequence_count": sequences,
                    "window_count": windows,
                    **metrics[domain]["__macro__"],
                }
            )
    return rows


def update_violation(acc: dict, key: str, values: np.ndarray, valid: np.ndarray) -> None:
    selected = values[valid]
    if not selected.size:
        return
    row = acc.setdefault(key, {"n": 0, "violations": 0, "magnitude_sum": 0.0, "max": 0.0})
    row["n"] += int(selected.size)
    positive = selected[selected > 0]
    row["violations"] += int(positive.size)
    row["magnitude_sum"] += float(positive.sum())
    if positive.size:
        row["max"] = max(row["max"], float(positive.max()))


def finalize_violations(acc: dict) -> list[dict]:
    rows = []
    for key, values in sorted(acc.items()):
        constraint, domain, feature = key.split("|", 2)
        n = values["n"]
        violations = values["violations"]
        rows.append(
            {
                "constraint": constraint,
                "domain": domain,
                "feature": feature,
                "n": n,
                "violations": violations,
                "violation_rate": violations / n if n else None,
                "mean_violation_magnitude": values["magnitude_sum"] / violations if violations else 0.0,
                "max_violation_magnitude": values["max"],
            }
        )
    return rows


def mechanism_metrics(model, loader, normalizer, schema, device, desc: str) -> dict:
    violations: dict[str, dict] = {}
    water = {"n": 0, "sum": 0.0, "abs": 0.0, "sq": 0.0, "gt10": 0, "max_abs": 0.0}
    model.eval()
    with torch.no_grad():
        for raw in tqdm(loader, desc=desc, unit="batch", dynamic_ncols=True):
            output = model(to_device(raw, device))
            for domain in DOMAINS:
                if domain not in schema or domain not in output:
                    continue
                pred = normalizer.inverse(domain, output[domain].detach().cpu().numpy())
                mask = raw[f"{domain}_future_mask"].numpy().astype(bool)
                for index, feature in enumerate(schema[domain]):
                    values = pred[..., index]
                    valid = mask[..., index]
                    if feature in NONNEGATIVE.get(domain, set()):
                        update_violation(
                            violations,
                            f"nonnegative|{domain}|{feature}",
                            np.maximum(-values, 0.0),
                            valid,
                        )
                    if domain == "aquacrop" and feature in {"canopy_cover", "canopy_cover_ns"}:
                        excess = np.maximum(-values, 0.0) + np.maximum(values - 1.0, 0.0)
                        update_violation(violations, f"bounds|{domain}|{feature}", excess, valid)
                    if feature in MONOTONIC.get(domain, set()) and values.shape[1] > 1:
                        decrease = np.maximum(values[:, :-1] - values[:, 1:], 0.0)
                        pair_valid = valid[:, :-1] & valid[:, 1:]
                        update_violation(
                            violations,
                            f"monotonic|{domain}|{feature}",
                            decrease,
                            pair_valid,
                        )

            if "soil" not in output or not all(name in schema.get("soil", []) for name in WATER_NAMES):
                continue
            soil = normalizer.inverse("soil", output["soil"].detach().cpu().numpy())
            previous = normalizer.inverse("soil", raw["soil_history"][:, -1].numpy())
            future_mask = raw["soil_future_mask"].numpy().astype(bool)
            history_mask = raw["soil_history_mask"][:, -1].numpy().astype(bool)
            index = {name: schema["soil"].index(name) for name in WATER_NAMES}
            wr = soil[..., index["water_flux__Wr"]]
            delta = np.concatenate(
                [wr[:, :1] - previous[:, None, index["water_flux__Wr"]], wr[:, 1:] - wr[:, :-1]],
                axis=1,
            )
            inputs = (
                soil[..., index["water_flux__Infl"]]
                + soil[..., index["water_flux__CR"]]
                + soil[..., index["water_flux__GwIn"]]
            )
            outputs = (
                soil[..., index["water_flux__Runoff"]]
                + soil[..., index["water_flux__DeepPerc"]]
                + soil[..., index["water_flux__TileDrain"]]
                + soil[..., index["water_flux__Es"]]
                + soil[..., index["water_flux__Tr"]]
            )
            residual = delta - (inputs - outputs)
            valid = np.stack([future_mask[..., index[name]] for name in WATER_NAMES], axis=-1).all(-1)
            valid[:, 0] &= history_mask[:, index["water_flux__Wr"]]
            selected = residual[valid]
            if selected.size:
                water["n"] += int(selected.size)
                water["sum"] += float(selected.sum())
                water["abs"] += float(np.abs(selected).sum())
                water["sq"] += float(np.square(selected).sum())
                water["gt10"] += int((np.abs(selected) > 10.0).sum())
                water["max_abs"] = max(water["max_abs"], float(np.abs(selected).max()))

    rows = finalize_violations(violations)
    water_result = {"available": bool(water["n"]), "n": water["n"]}
    if water["n"]:
        water_result.update(
            {
                "bias_mm": water["sum"] / water["n"],
                "mae_mm": water["abs"] / water["n"],
                "rmse_mm": (water["sq"] / water["n"]) ** 0.5,
                "fraction_abs_gt_10mm": water["gt10"] / water["n"],
                "max_abs_mm": water["max_abs"],
            }
        )
    return {"water_balance": water_result, "violations": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Stratified predictive and physical evaluation")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--external-processed-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device("auto")
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    cfg = checkpoint["config"]
    schema = checkpoint["schema"]
    normalizer = FeatureNormalizer.load(checkpoint_path.parent / "normalizer.json")

    internal = SequenceStore(cfg["data"]["processed_dir"], cfg["data"].get("cache_size", 8))
    external = SequenceStore(args.external_processed_dir, cfg["data"].get("cache_size", 8))
    if not compatible_schema(internal.schema, schema) or not compatible_schema(external.schema, schema):
        raise ValueError("Processed-data schema is incompatible with checkpoint schema")
    split = split_sequence_records(cfg, internal.records)
    train_signatures = {record["treatment_signature"] for record in split["train"]}

    scenarios: OrderedDict[str, tuple[SequenceStore, list[dict]]] = OrderedDict()
    scenarios["same_year_test"] = (internal, split["test"])
    for year in (2014, 2015):
        records = [record for record in external.records if int(record["year"]) == year]
        scenarios[f"weather_{year}_all"] = (external, records)
        scenarios[f"weather_{year}_seen_treatment"] = (
            external,
            [record for record in records if record["treatment_signature"] in train_signatures],
        )
        scenarios[f"weather_{year}_unseen_treatment"] = (
            external,
            [record for record in records if record["treatment_signature"] not in train_signatures],
        )

    predictive: list[dict] = []
    mechanism_rows: list[dict] = []
    scenario_info: dict[str, dict] = {}
    for scenario, (store, records) in scenarios.items():
        if not records:
            continue
        loader = make_loader(cfg, store, records, normalizer)
        metrics = evaluate_model(model, loader, normalizer, schema, device, f"Predictive {scenario}")
        save_metrics(metrics, output_dir / "metrics" / f"{scenario}.json")
        predictive.extend(predictive_rows(scenario, metrics, len(records), len(loader.dataset)))
        physical = mechanism_metrics(model, loader, normalizer, schema, device, f"Physical {scenario}")
        (output_dir / "mechanistic").mkdir(parents=True, exist_ok=True)
        (output_dir / "mechanistic" / f"{scenario}.json").write_text(
            json.dumps(physical, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        water = physical["water_balance"]
        mechanism_rows.append({"scenario": scenario, "constraint": "water_balance", **water})
        mechanism_rows.extend({"scenario": scenario, **row} for row in physical["violations"])
        scenario_info[scenario] = {
            "sequence_count": len(records),
            "window_count": len(loader.dataset),
        }

    write_csv(output_dir / "tables" / "predictive_macro.csv", predictive)
    write_csv(output_dir / "tables" / "mechanistic_consistency.csv", mechanism_rows)
    (output_dir / "scenario_info.json").write_text(
        json.dumps(scenario_info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Supplemental evaluation completed: {output_dir}")


if __name__ == "__main__":
    main()
