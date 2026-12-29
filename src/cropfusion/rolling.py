from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch

from .data.dataset import split_sequence_records
from .data.normalization import FeatureNormalizer


DOMAINS = ("dssat", "wofost", "aquacrop")


def sequence_catalog(
    cfg: dict,
    split: str = "test",
    processed_dir: str | Path | None = None,
) -> tuple[Path, list[dict]]:
    """Return sequences from the exact train/val/test split stored in the checkpoint config."""
    if split not in {"train", "val", "test"}:
        raise ValueError("split must be train, val or test")
    root = Path(processed_dir or cfg["data"]["processed_dir"]).expanduser()
    index_path = root / "index.json"
    if not index_path.exists():
        raise FileNotFoundError(
            f"Processed-data index not found: {index_path}. "
            "Use --processed-dir if the data was moved after training."
        )
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    records = split_sequence_records(cfg, payload["sequences"])[split]
    return root, records


def select_sequence(
    cfg: dict,
    split: str = "test",
    sequence_id: str | None = None,
    sequence_index: int = 0,
    processed_dir: str | Path | None = None,
) -> tuple[Path, dict]:
    """Select one prepared sequence without requiring the user to locate its NPZ filename."""
    root, records = sequence_catalog(cfg, split, processed_dir)
    if not records:
        raise ValueError(f"The {split!r} split contains no sequences")
    if sequence_id is not None:
        matches = [record for record in records if record["sequence_id"] == sequence_id]
        if not matches:
            raise ValueError(
                f"Sequence {sequence_id!r} is not in the {split} split; "
                "run with --list-sequences to see valid IDs"
            )
        record = matches[0]
    else:
        if sequence_index < 0 or sequence_index >= len(records):
            raise IndexError(
                f"--sequence-index {sequence_index} is outside the {split} split "
                f"(valid range: 0..{len(records) - 1})"
            )
        record = records[sequence_index]
    path = root / record["file"]
    if not path.exists():
        raise FileNotFoundError(f"Prepared sequence not found: {path}")
    return path, record


def resolve_indicators(
    requested: Iterable[str] | None, schema: dict[str, list[str]]
) -> list[tuple[str, str]]:
    """Resolve user-facing indicator names to (domain, exact schema name) pairs."""
    tokens: list[str] = []
    for value in requested or []:
        tokens.extend(part.strip() for part in value.split(",") if part.strip())
    if not tokens:
        return [(domain, schema[domain][0]) for domain in DOMAINS if schema.get(domain)]

    resolved: list[tuple[str, str]] = []
    for token in tokens:
        parts = re.split(r":|__", token, maxsplit=1)
        if len(parts) == 2:
            domain, name = parts[0].lower(), parts[1]
            if domain not in DOMAINS or domain not in schema:
                raise ValueError(
                    f"Unknown or unavailable domain in indicator {token!r}; "
                    "use a domain present in this checkpoint"
                )
            matches = [item for item in schema[domain] if item.casefold() == name.casefold()]
        else:
            matches_with_domain = [
                (domain, item)
                for domain in DOMAINS
                for item in schema.get(domain, [])
                if item.casefold() == token.casefold()
            ]
            if len(matches_with_domain) > 1:
                raise ValueError(
                    f"Indicator {token!r} exists in multiple domains; prefix it with a domain name"
                )
            if not matches_with_domain:
                matches = []
                domain = ""
            else:
                domain, exact = matches_with_domain[0]
                matches = [exact]
        if not matches:
            available = ", ".join(
                f"{domain.upper()}:{name}"
                for domain in DOMAINS
                for name in schema.get(domain, [])
            )
            raise ValueError(f"Unknown indicator {token!r}. Available indicators: {available}")
        pair = (domain, matches[0])
        if pair not in resolved:
            resolved.append(pair)
    return resolved


def _make_batch(
    data: dict[str, np.ndarray],
    starts: list[int],
    history: int,
    horizon: int,
    normalizer: FeatureNormalizer,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    batch: dict[str, torch.Tensor] = {}
    crop_domains = tuple(key for key in DOMAINS if key in data)
    for key in (*crop_domains, "soil"):
        values = np.stack([data[key][start - history : start] for start in starts])
        mask = np.stack([data[f"{key}_mask"][start - history : start] for start in starts])
        batch[f"{key}_history"] = torch.from_numpy(
            normalizer.transform(key, values, mask)
        ).to(device)
        batch[f"{key}_history_mask"] = torch.from_numpy(mask.astype(np.float32)).to(device)
    actions = np.stack([data["action"][start : start + horizon] for start in starts])
    action_mask = np.stack(
        [data["action_mask"][start : start + horizon] for start in starts]
    )
    batch["action_future"] = torch.from_numpy(
        normalizer.transform("action", actions, action_mask)
    ).to(device)
    batch["action_future_mask"] = torch.from_numpy(action_mask.astype(np.float32)).to(device)
    return batch


def rolling_forecast_npz(
    model,
    npz_path: str | Path,
    normalizer: FeatureNormalizer,
    schema: dict[str, list[str]],
    history: int,
    horizon: int,
    device: torch.device,
    start_date: str | None = None,
    end_date: str | None = None,
    stride: int = 1,
    batch_size: int = 64,
) -> pd.DataFrame:
    """Walk forecast origins forward and return predictions in tidy/long form.

    Each window uses only the preceding ``history`` rows as state input. Actual
    observations inside the forecast window are used solely for verification.
    """
    if horizon < 1 or history < 1 or stride < 1 or batch_size < 1:
        raise ValueError("history, horizon, stride and batch_size must be positive")
    with np.load(npz_path) as source:
        data = {name: source[name] for name in source.files}
    dates = data["dates"].astype("datetime64[D]")
    earliest = np.datetime64(start_date, "D") if start_date else None
    latest = np.datetime64(end_date, "D") if end_date else None
    starts = [
        start
        for start in range(history, len(dates) - horizon + 1, stride)
        if (earliest is None or dates[start] >= earliest)
        and (latest is None or dates[start] <= latest)
        and (
            any(
                data[f"{domain}_mask"][start : start + horizon].any()
                for domain in DOMAINS if domain in schema and domain in data
            )
        )
    ]
    if not starts:
        raise ValueError(
            "No evaluable rolling windows match the requested dates and forecast horizon"
        )

    rows: list[dict[str, object]] = []
    model.eval()
    for offset in range(0, len(starts), batch_size):
        chunk = starts[offset : offset + batch_size]
        batch = _make_batch(data, chunk, history, horizon, normalizer, device)
        with torch.no_grad():
            output = model(batch)
        predictions = {
            domain: normalizer.inverse(domain, output[domain].detach().cpu().numpy())
            for domain in DOMAINS if domain in schema
        }
        for batch_index, start in enumerate(chunk):
            for domain in DOMAINS:
                if domain not in schema:
                    continue
                for feature_index, indicator in enumerate(schema[domain]):
                    baseline = (
                        float(data[domain][start - 1, feature_index])
                        if data[f"{domain}_mask"][start - 1, feature_index]
                        else np.nan
                    )
                    for lead in range(horizon):
                        observed = bool(data[f"{domain}_mask"][start + lead, feature_index])
                        rows.append(
                            {
                                "domain": domain,
                                "indicator": indicator,
                                "forecast_origin": str(dates[start - 1]),
                                "forecast_start": str(dates[start]),
                                "target_date": str(dates[start + lead]),
                                "horizon": lead + 1,
                                "actual": (
                                    float(data[domain][start + lead, feature_index])
                                    if observed
                                    else np.nan
                                ),
                                "predicted": float(
                                    predictions[domain][batch_index, lead, feature_index]
                                ),
                                "persistence": baseline,
                                "observed": observed,
                            }
                        )
    return pd.DataFrame.from_records(rows)


def _finite(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def _score(group: pd.DataFrame) -> dict[str, float | int | None]:
    valid = group[
        group["observed"].astype(bool)
        & np.isfinite(group["actual"])
        & np.isfinite(group["predicted"])
    ]
    if valid.empty:
        return {
            "n": 0,
            "mae": None,
            "rmse": None,
            "bias": None,
            "nrmse": None,
            "r2": None,
            "smape_percent": None,
            "persistence_mae": None,
            "persistence_rmse": None,
            "mae_skill": None,
            "rmse_skill": None,
        }
    actual = valid["actual"].to_numpy(dtype=float)
    predicted = valid["predicted"].to_numpy(dtype=float)
    error = predicted - actual
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(np.square(error))))
    variance = float(np.sum(np.square(actual - actual.mean())))
    sse = float(np.sum(np.square(error)))
    r2 = 1.0 - sse / variance if variance > 0 else np.nan
    nrmse = rmse / float(np.std(actual)) if np.std(actual) > 0 else np.nan
    denominator = np.abs(actual) + np.abs(predicted)
    smape_terms = np.divide(
        200.0 * np.abs(error),
        denominator,
        out=np.zeros_like(error),
        where=denominator > 1e-12,
    )

    baseline_valid = valid[np.isfinite(valid["persistence"])]
    if baseline_valid.empty:
        baseline_mae = baseline_rmse = mae_skill = rmse_skill = np.nan
    else:
        baseline_actual = baseline_valid["actual"].to_numpy(dtype=float)
        baseline = baseline_valid["persistence"].to_numpy(dtype=float)
        model_error = baseline_valid["predicted"].to_numpy(dtype=float) - baseline_actual
        baseline_error = baseline - baseline_actual
        model_mae = float(np.mean(np.abs(model_error)))
        model_rmse = float(np.sqrt(np.mean(np.square(model_error))))
        baseline_mae = float(np.mean(np.abs(baseline_error)))
        baseline_rmse = float(np.sqrt(np.mean(np.square(baseline_error))))
        mae_skill = 1.0 - model_mae / baseline_mae if baseline_mae > 0 else np.nan
        rmse_skill = 1.0 - model_rmse / baseline_rmse if baseline_rmse > 0 else np.nan
    return {
        "n": int(len(valid)),
        "mae": mae,
        "rmse": rmse,
        "bias": float(np.mean(error)),
        "nrmse": _finite(nrmse),
        "r2": _finite(r2),
        "smape_percent": float(np.mean(smape_terms)),
        "persistence_mae": _finite(baseline_mae),
        "persistence_rmse": _finite(baseline_rmse),
        "mae_skill": _finite(mae_skill),
        "rmse_skill": _finite(rmse_skill),
    }


def evaluate_rolling_forecasts(frame: pd.DataFrame) -> dict:
    """Compute overall and lead-time scores for every domain/indicator."""
    present_domains = tuple(dict.fromkeys(frame["domain"].tolist()))
    overall: dict[str, dict[str, dict]] = {domain: {} for domain in present_domains}
    by_horizon: dict[str, dict[str, dict[str, dict]]] = {}
    for (domain, indicator), group in frame.groupby(["domain", "indicator"], sort=False):
        overall[domain][indicator] = _score(group)
    for lead, lead_frame in frame.groupby("horizon", sort=True):
        day = f"day_{int(lead)}"
        by_horizon[day] = {domain: {} for domain in present_domains}
        for (domain, indicator), group in lead_frame.groupby(
            ["domain", "indicator"], sort=False
        ):
            by_horizon[day][domain][indicator] = _score(group)
    return {
        "summary": {
            "rolling_windows": int(frame[["forecast_start"]].drop_duplicates().shape[0]),
            "forecast_horizon": int(frame["horizon"].max()),
            "first_forecast_start": str(frame["forecast_start"].min()),
            "last_forecast_start": str(frame["forecast_start"].max()),
        },
        "overall": overall,
        "by_horizon": by_horizon,
    }


def save_rolling_plots(
    frame: pd.DataFrame,
    indicators: list[tuple[str, str]],
    output_dir: str | Path,
    max_trajectories: int = 80,
) -> list[Path]:
    """Plot selected rolling trajectories plus a lead-time diagnostics summary."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for domain, indicator in indicators:
        selected = frame[
            (frame["domain"] == domain) & (frame["indicator"] == indicator)
        ].copy()
        if selected.empty:
            continue
        selected["target_date"] = pd.to_datetime(selected["target_date"])
        selected["residual"] = selected["predicted"] - selected["actual"]
        origins = selected["forecast_start"].drop_duplicates().tolist()
        if len(origins) > max_trajectories:
            keep = np.linspace(0, len(origins) - 1, max_trajectories, dtype=int)
            origins = [origins[index] for index in keep]

        fig, (top, bottom) = plt.subplots(
            2, 1, figsize=(14, 8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]}
        )
        first_trajectory = True
        for origin in origins:
            trajectory = selected[selected["forecast_start"] == origin].sort_values("horizon")
            top.plot(
                trajectory["target_date"], trajectory["predicted"],
                color="#5B9BD5", alpha=0.18, linewidth=0.9,
                label="Individual rolling forecasts" if first_trajectory else None,
            )
            first_trajectory = False

        observed = (
            selected[selected["observed"]]
            .sort_values("target_date")
            .drop_duplicates("target_date")
        )
        top.plot(
            observed["target_date"], observed["actual"], color="#222222",
            linewidth=2.0, label="Observed", zorder=5,
        )
        consensus = selected.groupby("target_date", as_index=False)["predicted"].agg(
            median="median", lower=lambda values: values.quantile(0.10),
            upper=lambda values: values.quantile(0.90),
        )
        top.fill_between(
            consensus["target_date"], consensus["lower"], consensus["upper"],
            color="#4472C4", alpha=0.16, label="10–90% rolling spread",
        )
        top.plot(
            consensus["target_date"], consensus["median"], color="#2F5597",
            linewidth=1.6, linestyle="--", label="Rolling median",
        )
        top.set_ylabel(indicator)
        top.set_title(f"{domain.upper()} — {indicator}: rolling forecast")
        top.grid(alpha=0.22)
        top.legend(ncol=2, fontsize=9)
        scores = _score(selected)
        if scores["n"]:
            score_text = (
                f"MAE {scores['mae']:.3g}   RMSE {scores['rmse']:.3g}   "
                f"Bias {scores['bias']:.3g}"
            )
            if scores["r2"] is not None:
                score_text += f"   R² {scores['r2']:.3f}"
            if scores["rmse_skill"] is not None:
                score_text += f"   RMSE skill {scores['rmse_skill']:.3f}"
        else:
            score_text = "No observations available for verification"
        top.text(
            0.01,
            0.98,
            score_text,
            transform=top.transAxes,
            va="top",
            fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none"},
        )

        residuals = selected[np.isfinite(selected["residual"])]
        scatter = bottom.scatter(
            residuals["target_date"], residuals["residual"], c=residuals["horizon"],
            cmap="viridis", s=18, alpha=0.62,
        )
        bottom.axhline(0.0, color="black", linewidth=0.9)
        bottom.set_ylabel("Residual\n(predicted − observed)")
        bottom.set_xlabel("Verification date")
        bottom.grid(alpha=0.22)
        fig.colorbar(scatter, ax=bottom, label="Forecast horizon (days)", pad=0.01)
        bottom.xaxis.set_major_locator(mdates.AutoDateLocator())
        bottom.xaxis.set_major_formatter(
            mdates.ConciseDateFormatter(bottom.xaxis.get_major_locator())
        )
        fig.tight_layout()
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", indicator).strip("_") or "indicator"
        path = output_dir / f"rolling_{domain}_{safe_name}.png"
        fig.savefig(path, dpi=170, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)

    if indicators:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        plotted = False
        for domain, indicator in indicators:
            selected = frame[
                (frame["domain"] == domain) & (frame["indicator"] == indicator)
            ]
            if selected.empty:
                continue
            leads: list[int] = []
            nrmse_values: list[float] = []
            skill_values: list[float] = []
            for lead, group in selected.groupby("horizon", sort=True):
                scores = _score(group)
                leads.append(int(lead))
                nrmse_values.append(
                    float(scores["nrmse"]) if scores["nrmse"] is not None else np.nan
                )
                skill_values.append(
                    float(scores["rmse_skill"])
                    if scores["rmse_skill"] is not None
                    else np.nan
                )
            label = f"{domain.upper()}:{indicator}"
            axes[0].plot(leads, nrmse_values, marker="o", label=label)
            axes[1].plot(leads, skill_values, marker="o", label=label)
            plotted = True
        if plotted:
            axes[0].set_title("Normalized RMSE by forecast horizon")
            axes[0].set_ylabel("NRMSE (lower is better)")
            axes[1].set_title("Skill versus persistence by forecast horizon")
            axes[1].set_ylabel("RMSE skill (above 0 is better)")
            axes[1].axhline(0.0, color="black", linewidth=0.9)
            for axis in axes:
                axis.set_xlabel("Forecast horizon (days)")
                axis.grid(alpha=0.22)
                axis.legend(fontsize=8)
            fig.tight_layout()
            path = output_dir / "selected_horizon_metrics.png"
            fig.savefig(path, dpi=170, bbox_inches="tight")
            paths.append(path)
        plt.close(fig)
    return paths
