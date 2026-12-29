from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from collections import OrderedDict
from pathlib import Path

from cropfusion.data.dataset import SequenceStore, split_sequence_records
from cropfusion.data.normalization import FeatureNormalizer
from cropfusion.evaluation import evaluate_model, save_metrics
from cropfusion.training import load_checkpoint, resolve_device


def load_support(project: Path):
    path = project / "scripts" / "evaluate_supplemental.py"
    spec = importlib.util.spec_from_file_location("supplemental_support", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--external-processed-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--external-years", nargs="+", type=int, default=[2023, 2024, 2025])
    args = parser.parse_args()

    project = Path(__file__).resolve().parents[2]
    support = load_support(project)
    checkpoint_path = Path(args.checkpoint)
    output_dir = Path(args.output_dir)
    completion = output_dir / "evaluation_manifest.json"
    if completion.exists():
        raise FileExistsError(f"Refusing to overwrite completed evaluation: {completion}")
    output_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device("auto")
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    cfg = checkpoint["config"]
    schema = checkpoint["schema"]
    normalizer = FeatureNormalizer.load(checkpoint_path.parent / "normalizer.json")
    internal = SequenceStore(cfg["data"]["processed_dir"], cfg["data"].get("cache_size", 8))
    external = SequenceStore(args.external_processed_dir, cfg["data"].get("cache_size", 8))
    if not support.compatible_schema(internal.schema, schema) or not support.compatible_schema(external.schema, schema):
        raise ValueError("Processed-data schema is incompatible with checkpoint schema")
    split = split_sequence_records(cfg, internal.records)
    train_signatures = {row["treatment_signature"] for row in split["train"]}
    external_records = [row for row in external.records if int(row["year"]) in args.external_years]

    scenarios = OrderedDict()
    scenarios["cross_management_test"] = (internal, split["test"])
    for year in args.external_years:
        scenarios[f"cross_year_{year}_all"] = (
            external, [row for row in external_records if int(row["year"]) == year]
        )
    scenarios["cross_year_2023_2025_all"] = (external, external_records)
    scenarios["cross_year_seen_management"] = (
        external, [row for row in external_records if row["treatment_signature"] in train_signatures]
    )
    scenarios["cross_year_unseen_management"] = (
        external, [row for row in external_records if row["treatment_signature"] not in train_signatures]
    )

    predictive = []
    mechanism_rows = []
    scenario_info = {}
    for scenario, (store, records) in scenarios.items():
        if not records:
            raise RuntimeError(f"Scenario is empty: {scenario}")
        loader = support.make_loader(cfg, store, records, normalizer)
        metrics = evaluate_model(model, loader, normalizer, schema, device, f"Predictive {scenario}")
        save_metrics(metrics, output_dir / "metrics" / f"{scenario}.json")
        predictive.extend(support.predictive_rows(scenario, metrics, len(records), len(loader.dataset)))
        physical = support.mechanism_metrics(model, loader, normalizer, schema, device, f"Physical {scenario}")
        (output_dir / "mechanistic").mkdir(parents=True, exist_ok=True)
        (output_dir / "mechanistic" / f"{scenario}.json").write_text(
            json.dumps(physical, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        mechanism_rows.append({"scenario": scenario, "constraint": "water_balance", **physical["water_balance"]})
        mechanism_rows.extend({"scenario": scenario, **row} for row in physical["violations"])
        scenario_info[scenario] = {
            "sequence_count": len(records),
            "window_count": len(loader.dataset),
            "years": sorted({int(row["year"]) for row in records}),
            "unique_treatment_signatures": len({row["treatment_signature"] for row in records}),
        }

    support.write_csv(output_dir / "tables" / "predictive_macro.csv", predictive)
    support.write_csv(output_dir / "tables" / "mechanistic_consistency.csv", mechanism_rows)
    (output_dir / "scenario_info.json").write_text(
        json.dumps(scenario_info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    completion.write_text(
        json.dumps(
            {
                "status": "complete",
                "checkpoint": str(checkpoint_path),
                "checkpoint_sha256": sha256(checkpoint_path),
                "external_years": args.external_years,
                "scenarios": scenario_info,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Protocol evaluation completed: {output_dir}")


if __name__ == "__main__":
    main()
