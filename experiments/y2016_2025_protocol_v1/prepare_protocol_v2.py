from __future__ import annotations

import argparse
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

from cropfusion.config import load_config
from cropfusion.data.dataset import SequenceStore, split_sequence_records
from cropfusion.data.prepare import prepare_all


def external_roots(data_root: Path) -> list[dict]:
    return [
        {
            "path": str(data_root / "dssat" / f"y{year}"),
            "paired_path": str(data_root / "wofost" / f"y{year}"),
            "aquacrop_path": str(data_root / "aquacrop" / f"y{year}" / "t000000-t000999"),
            "year": year,
        }
        for year in range(2023, 2026)
    ]


def ensure_cache(cfg: dict) -> Path:
    index = Path(cfg["data"]["processed_dir"]) / "index.json"
    if not index.exists():
        prepare_all(cfg, force=False)
    return index


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--external-data-root", required=True)
    parser.add_argument("--external-processed-dir", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    ensure_cache(cfg)
    internal = SequenceStore(cfg["data"]["processed_dir"], cfg["data"].get("cache_size", 8))
    if len(internal.records) != 7000:
        raise RuntimeError(f"Expected 7000 internal sequences, found {len(internal.records)}")
    year_counts = Counter(int(row["year"]) for row in internal.records)
    if year_counts != Counter({year: 1000 for year in range(2016, 2023)}):
        raise RuntimeError(f"Unexpected internal year counts: {year_counts}")
    split = split_sequence_records(cfg, internal.records)
    expected_records = {"train": 5040, "val": 560, "test": 1400}
    record_counts = {name: len(rows) for name, rows in split.items()}
    signature_sets = {
        name: {row["treatment_signature"] for row in rows} for name, rows in split.items()
    }
    signature_counts = {name: len(values) for name, values in signature_sets.items()}
    if record_counts != expected_records or signature_counts != {"train": 720, "val": 80, "test": 200}:
        raise RuntimeError(
            f"Split is not exact: records={record_counts}, signatures={signature_counts}"
        )
    if any(signature_sets[a] & signature_sets[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise RuntimeError("Treatment-signature leakage detected")

    external_cfg = deepcopy(cfg)
    external_cfg["data"]["roots"] = external_roots(Path(args.external_data_root))
    external_cfg["data"]["processed_dir"] = str(Path(args.external_processed_dir))
    ensure_cache(external_cfg)
    external = SequenceStore(args.external_processed_dir, cfg["data"].get("cache_size", 8))
    external_counts = Counter(int(row["year"]) for row in external.records)
    if external_counts != Counter({year: 1000 for year in range(2023, 2026)}):
        raise RuntimeError(f"Unexpected external year counts: {external_counts}")
    if external.schema != internal.schema:
        raise RuntimeError("Internal/external processed schemas differ")

    report = {
        "status": "validated",
        "split_seed": int(cfg["training"]["seed"]),
        "split_ratio": cfg["data"]["split"],
        "internal_years": list(range(2016, 2023)),
        "external_years": list(range(2023, 2026)),
        "internal_sequence_counts": dict(sorted(year_counts.items())),
        "external_sequence_counts": dict(sorted(external_counts.items())),
        "split_record_counts": record_counts,
        "split_signature_counts": signature_counts,
        "signature_leakage": False,
        "schema": internal.schema,
    }
    path = Path(args.report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
