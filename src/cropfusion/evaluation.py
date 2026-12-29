from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .data.normalization import FeatureNormalizer
from .training import to_device


def _empty_stats(shape: int | tuple[int, ...]) -> dict[str, np.ndarray]:
    return {
        "count": np.zeros(shape),
        "abs": np.zeros(shape),
        "sq": np.zeros(shape),
        "sum_y": np.zeros(shape),
        "sum_y2": np.zeros(shape),
    }


def _update_stats(
    stats: dict[str, np.ndarray],
    error: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    axes: tuple[int, ...],
) -> None:
    stats["count"] += mask.sum(axis=axes)
    stats["abs"] += np.abs(error).sum(axis=axes)
    stats["sq"] += np.square(error).sum(axis=axes)
    stats["sum_y"] += np.where(mask, target, 0.0).sum(axis=axes)
    stats["sum_y2"] += np.where(mask, np.square(target), 0.0).sum(axis=axes)


def _finalize_stats(stats: dict[str, np.ndarray], names: list[str]) -> dict:
    count = np.maximum(stats["count"], 1.0)
    mae = stats["abs"] / count
    rmse = np.sqrt(stats["sq"] / count)
    total_variance = stats["sum_y2"] - np.square(stats["sum_y"]) / count
    ratio = np.full_like(total_variance, np.nan, dtype=np.float64)
    np.divide(stats["sq"], total_variance, out=ratio, where=total_variance > 0)
    r2 = 1.0 - ratio
    nrmse = np.sqrt(ratio)
    result = {
        name: {
            "mae": float(mae[i]),
            "rmse": float(rmse[i]),
            "nrmse": float(nrmse[i]),
            "r2": float(r2[i]),
            "n": int(stats["count"][i]),
        }
        for i, name in enumerate(names)
    }
    valid = stats["count"] > 0
    finite_r2 = r2[valid & np.isfinite(r2)]
    finite_nrmse = nrmse[valid & np.isfinite(nrmse)]
    result["__macro__"] = {
        "mae": float(np.mean(mae[valid])) if valid.any() else None,
        "rmse": float(np.mean(rmse[valid])) if valid.any() else None,
        "nrmse": float(np.mean(finite_nrmse)) if finite_nrmse.size else None,
        "r2": float(np.mean(finite_r2)) if finite_r2.size else None,
    }
    return result


def evaluate_model(
    model,
    loader,
    normalizer: FeatureNormalizer,
    schema,
    device,
    progress_desc: str | None = None,
) -> dict:
    domains = tuple(key for key in ("dssat", "wofost", "aquacrop") if key in schema)
    accumulators = {key: _empty_stats(len(schema[key])) for key in domains}
    horizon_accumulators: dict[str, dict[str, np.ndarray]] = {}
    model.eval()
    with torch.no_grad():
        batch_iterator = (
            tqdm(loader, desc=progress_desc, unit="batch", dynamic_ncols=True)
            if progress_desc
            else loader
        )
        for raw in batch_iterator:
            batch = to_device(raw, device)
            output = model(batch)
            for key in domains:
                pred = output[key].detach().cpu().numpy()
                target = raw[f"{key}_future"].numpy()
                mask = raw[f"{key}_future_mask"].numpy().astype(bool)
                pred = normalizer.inverse(key, pred)
                target = normalizer.inverse(key, target)
                error = np.where(mask, pred - target, 0.0)
                _update_stats(
                    accumulators[key], error, target, mask, tuple(range(error.ndim - 1))
                )
                if key not in horizon_accumulators:
                    horizon_accumulators[key] = _empty_stats((error.shape[1], error.shape[2]))
                _update_stats(horizon_accumulators[key], error, target, mask, (0,))
    metrics = {
        key: _finalize_stats(accumulators[key], schema[key])
        for key in domains
    }
    metrics["__by_horizon__"] = {}
    for key in domains:
        horizon_stats = horizon_accumulators.get(key)
        metrics["__by_horizon__"][key] = {}
        if horizon_stats is None:
            continue
        for day in range(horizon_stats["count"].shape[0]):
            day_stats = {name: values[day] for name, values in horizon_stats.items()}
            metrics["__by_horizon__"][key][f"day_{day + 1}"] = _finalize_stats(
                day_stats, schema[key]
            )
    return metrics


def save_metrics(metrics: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")


def save_evaluation_plots(metrics: dict, output_dir: str | Path) -> list[Path]:
    """Render headless-server-safe PNG summaries and return their paths."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    domains = tuple(key for key in ("dssat", "wofost", "aquacrop") if key in metrics)
    colors = {"dssat": "#4472C4", "wofost": "#ED7D31", "aquacrop": "#70AD47"}
    for domain in domains:
        names = [name for name in metrics[domain] if not name.startswith("__")]
        if not names:
            continue
        height = max(6.0, 0.30 * len(names))
        fig, axes = plt.subplots(1, 3, figsize=(19, height), sharey=True)
        positions = np.arange(len(names))
        for axis, metric_name, title in zip(
            axes, ("mae", "rmse", "r2"), ("MAE", "RMSE", "R-squared")
        ):
            values = [metrics[domain][name][metric_name] for name in names]
            axis.barh(positions, values, color="#4472C4")
            axis.set_title(title)
            axis.grid(axis="x", alpha=0.25)
            if metric_name == "r2":
                axis.axvline(0.0, color="black", linewidth=0.8)
        axes[0].set_yticks(positions, names, fontsize=8)
        axes[0].invert_yaxis()
        fig.suptitle(f"{domain.upper()} test metrics (original physical scale)")
        fig.tight_layout()
        path = output_dir / f"{domain}_metrics.png"
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)

        days = metrics.get("__by_horizon__", {}).get(domain, {})
        if days:
            day_names = list(days)
            matrix = np.array(
                [
                    [days[day][name]["r2"] for day in day_names]
                    for name in names
                ],
                dtype=float,
            )
            fig, axis = plt.subplots(figsize=(max(8, len(day_names) * 1.1), height))
            image = axis.imshow(
                np.ma.masked_invalid(matrix), aspect="auto", cmap="RdYlBu", vmin=-1, vmax=1
            )
            axis.set_xticks(
                np.arange(len(day_names)),
                [f"Day +{i + 1}" for i in range(len(day_names))],
            )
            axis.set_yticks(np.arange(len(names)), names, fontsize=8)
            axis.set_xlabel("Forecast horizon")
            axis.set_title(
                f"{domain.upper()} R-squared by forecast horizon "
                "(display clipped to [-1, 1])"
            )
            fig.colorbar(image, ax=axis, label="R-squared")
            fig.tight_layout()
            path = output_dir / f"{domain}_r2_by_horizon.png"
            fig.savefig(path, dpi=160, bbox_inches="tight")
            plt.close(fig)
            paths.append(path)

    by_horizon = metrics.get("__by_horizon__", {})
    if any(by_horizon.get(domain) for domain in domains):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for domain in domains:
            color = colors[domain]
            days = by_horizon.get(domain, {})
            if not days:
                continue
            x = np.arange(1, len(days) + 1)
            macro = [value["__macro__"] for value in days.values()]
            axes[0].plot(
                x,
                [value["r2"] for value in macro],
                marker="o",
                label=domain.upper(),
                color=color,
            )
            axes[1].plot(
                x,
                [value["nrmse"] for value in macro],
                marker="o",
                label=domain.upper(),
                color=color,
            )
        axes[0].set_title("Macro R-squared by forecast horizon")
        axes[0].axhline(0.0, color="black", linewidth=0.8)
        axes[0].set_ylabel("Mean feature R-squared")
        axes[1].set_title("Macro normalized RMSE by forecast horizon")
        axes[1].set_ylabel("Mean feature NRMSE")
        for axis in axes:
            axis.set_xlabel("Forecast day")
            axis.grid(alpha=0.25)
            axis.legend()
        fig.tight_layout()
        path = output_dir / "forecast_horizon_summary.png"
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths
