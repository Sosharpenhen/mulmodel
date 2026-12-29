from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _macro_row(label: str, metrics: dict) -> dict[str, str | float | None]:
    row: dict[str, str | float | None] = {"model": label}
    for domain in ("dssat", "wofost", "aquacrop"):
        if domain not in metrics:
            continue
        macro = metrics[domain]["__macro__"]
        for metric in ("mae", "rmse", "nrmse", "r2"):
            row[f"{domain}_{metric}"] = macro.get(metric)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Combine model metric JSON files into one table")
    parser.add_argument(
        "metrics",
        nargs="+",
        help="LABEL=path/to/metrics_test.json (one entry for each model)",
    )
    parser.add_argument("--output", default="comparison.csv")
    args = parser.parse_args()
    rows = []
    for item in args.metrics:
        if "=" not in item:
            raise ValueError(f"Expected LABEL=PATH, got: {item}")
        label, raw_path = item.split("=", 1)
        metrics = json.loads(Path(raw_path).read_text(encoding="utf-8"))
        rows.append(_macro_row(label, metrics))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Comparison: {output}")


if __name__ == "__main__":
    main()
