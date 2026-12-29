from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats


MODELS = [
    "main_private_context",
    "baseline_persistence", "baseline_gru", "baseline_dlinear", "baseline_patchtst", "baseline_rssm",
    "baseline_mean_fusion", "baseline_static_fusion", "baseline_gated_fusion",
    "ablation_no_aquacrop", "ablation_no_mechanistic", "ablation_static_soil",
    "ablation_no_private_context", "ablation_equal_fusion",
]
SEEDS = (42, 43, 44)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def mean_row(values: list[float]) -> tuple[float, float, float, float]:
    array = np.asarray(values, dtype=float)
    mean = float(array.mean())
    std = float(array.std(ddof=1)) if len(array) > 1 else 0.0
    half = float(stats.t.ppf(0.975, len(array) - 1) * std / math.sqrt(len(array))) if len(array) > 1 else 0.0
    return mean, std, mean - half, mean + half


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval-root", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    root = Path(args.eval_root)
    output = Path(args.output_dir)

    predictive = {}
    mechanism_rows = []
    coverage = {}
    for model in MODELS:
        coverage[model] = []
        for seed in SEEDS:
            run = root / model / f"seed{seed}"
            manifest = run / "evaluation_manifest.json"
            if not manifest.is_file():
                raise FileNotFoundError(manifest)
            coverage[model].append(seed)
            for row in read_csv(run / "tables" / "predictive_macro.csv"):
                predictive[(model, seed, row["scenario"], row["domain"])] = row
            for row in read_csv(run / "tables" / "mechanistic_consistency.csv"):
                mechanism_rows.append({"model": model, "seed": seed, **row})

    summary = []
    buckets = defaultdict(list)
    for (model, seed, scenario, domain), row in predictive.items():
        for metric in ("mae", "rmse", "nrmse", "r2"):
            buckets[(model, scenario, domain, metric)].append(float(row[metric]))
    for key, values in sorted(buckets.items()):
        mean, std, low, high = mean_row(values)
        model, scenario, domain, metric = key
        summary.append({"model": model, "scenario": scenario, "domain": domain, "metric": metric,
                        "n_seeds": len(values), "mean": mean, "std": std, "ci95_low": low, "ci95_high": high})

    tests = []
    main = "main_private_context"
    for model in MODELS:
        if model == main:
            continue
        pairs = sorted({(scenario, domain) for m, _, scenario, domain in predictive if m == main}
                       & {(scenario, domain) for m, _, scenario, domain in predictive if m == model})
        for scenario, domain in pairs:
            for metric in ("nrmse", "r2"):
                a = np.asarray([float(predictive[(main, seed, scenario, domain)][metric]) for seed in SEEDS])
                b = np.asarray([float(predictive[(model, seed, scenario, domain)][metric]) for seed in SEEDS])
                t = stats.ttest_rel(a, b)
                try:
                    w = stats.wilcoxon(a, b, alternative="two-sided").pvalue
                except ValueError:
                    w = float("nan")
                tests.append({"model_a": main, "model_b": model, "scenario": scenario, "domain": domain,
                              "metric": metric, "paired_seeds": 3, "mean_a_minus_b": float((a-b).mean()),
                              "paired_t_p": float(t.pvalue), "wilcoxon_p": float(w)})

    mechanism_summary = []
    mb = defaultdict(list)
    numeric_fields = ("bias_mm", "mae_mm", "rmse_mm", "fraction_abs_gt_10mm", "max_abs_mm",
                      "violation_rate", "mean_violation_magnitude", "max_violation_magnitude")
    for row in mechanism_rows:
        identity = (row["model"], row["scenario"], row.get("constraint", ""), row.get("domain", ""), row.get("feature", ""))
        for field in numeric_fields:
            value = row.get(field, "")
            if value not in ("", None):
                mb[identity + (field,)].append(float(value))
    for key, values in sorted(mb.items()):
        mean, std, low, high = mean_row(values)
        model, scenario, constraint, domain, feature, metric = key
        mechanism_summary.append({"model": model, "scenario": scenario, "constraint": constraint,
                                  "domain": domain, "feature": feature, "metric": metric,
                                  "n_seeds": len(values), "mean": mean, "std": std,
                                  "ci95_low": low, "ci95_high": high})

    write_csv(output / "predictive_multiseed_summary.csv", summary)
    write_csv(output / "paired_significance_main_vs_all.csv", tests)
    write_csv(output / "mechanistic_multiseed_summary.csv", mechanism_summary)
    (output / "summary_manifest.json").write_text(
        json.dumps({"status": "complete", "models": MODELS, "seeds": list(SEEDS), "coverage": coverage},
                   indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Protocol summary completed: {output}")


if __name__ == "__main__":
    main()
