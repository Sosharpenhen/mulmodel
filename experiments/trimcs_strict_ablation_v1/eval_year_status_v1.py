"""Evaluate existing TriMCS checkpoints by external year and management status.

This is a staging copy for the A11-backed project. It performs inference only;
it neither trains nor changes model checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

from cropfusion.data.dataset import SequenceStore, split_sequence_records
from cropfusion.data.normalization import FeatureNormalizer
from cropfusion.evaluation import evaluate_model, save_metrics
from cropfusion.training import load_checkpoint, resolve_device
from scripts.evaluate_supplemental import make_loader


DOMAINS = ("dssat", "wofost", "aquacrop")


def existing_path(value: str) -> Path:
    path = Path(value)
    if path.exists():
        return path
    raise FileNotFoundError(value)


def macro(metrics: dict, reference: dict | None = None) -> tuple[float, dict[str, float]]:
    by_domain = {}
    for domain in DOMAINS:
        scores = []
        for feature, row in metrics[domain].items():
            if feature.startswith("__") or not row.get("n"):
                continue
            if reference is None:
                score = row.get("nrmse")
            else:
                ref = reference[domain].get(feature, {})
                ref_rmse, ref_nrmse = ref.get("rmse"), ref.get("nrmse")
                if not ref_rmse or not ref_nrmse:
                    continue
                score = row["rmse"] / (ref_rmse / ref_nrmse)
            if score is not None and math.isfinite(score):
                scores.append(float(score))
        if not scores:
            raise ValueError(f"No valid scores for {domain}")
        by_domain[domain] = statistics.mean(scores)
    return statistics.mean(by_domain.values()), by_domain


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--external-processed-dir", required=True)
    parser.add_argument("--reference-evaluation-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    checkpoint_path = existing_path(args.checkpoint)
    external_dir = existing_path(args.external_processed_dir)
    reference_dir = existing_path(args.reference_evaluation_dir)
    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics").mkdir(exist_ok=True)

    device = resolve_device("auto")
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    cfg, schema = checkpoint["config"], checkpoint["schema"]
    if tuple(x for x in DOMAINS if x in schema) != DOMAINS:
        raise ValueError("Expected all three simulator domains")
    normalizer = FeatureNormalizer.load(checkpoint_path.parent / "normalizer.json")
    internal = SequenceStore(existing_path(cfg["data"]["processed_dir"]), cfg["data"].get("cache_size", 8))
    external = SequenceStore(external_dir, cfg["data"].get("cache_size", 8))
    if any(external.schema.get(k) != schema[k] for k in schema):
        raise ValueError("External schema differs from checkpoint schema")
    train_signatures = {r["treatment_signature"] for r in split_sequence_records(cfg, internal.records)["train"]}

    summary = []
    for year in (2023, 2024, 2025):
        reference = json.loads((reference_dir / "metrics" / f"cross_year_{year}_all.json").read_text())
        for status in ("seen", "unseen"):
            selected = [r for r in external.records if int(r["year"]) == year
                        and (r["treatment_signature"] in train_signatures) == (status == "seen")]
            if not selected:
                raise ValueError(f"Empty group: {year} {status}")
            loader = make_loader(cfg, external, selected, normalizer)
            metrics = evaluate_model(model, loader, normalizer, schema, device, f"{year}-{status}")
            save_metrics(metrics, out / "metrics" / f"{year}_{status}.json")
            own, own_domains = macro(metrics)
            annual, annual_domains = macro(metrics, reference)
            summary.append({
                "year": year,
                "status": status,
                "sequence_count": len(selected),
                "unique_signatures": len({r["treatment_signature"] for r in selected}),
                "window_count": len(loader.dataset),
                "nrmse_own_group": own,
                "nrmse_year_reference": annual,
                **{f"{k}_own_group": v for k, v in own_domains.items()},
                **{f"{k}_year_reference": v for k, v in annual_domains.items()},
            })
            print(json.dumps(summary[-1], ensure_ascii=False), flush=True)

    with (out / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    (out / "manifest.json").write_text(json.dumps({
        "status": "complete",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "external_processed_dir": str(external_dir),
        "reference_evaluation_dir": str(reference_dir),
        "groups": len(summary),
        "normalization": "own-group NRMSE and same-year all-treatment target-SD NRMSE",
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
