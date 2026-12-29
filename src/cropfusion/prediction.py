from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data.normalization import FeatureNormalizer


def predict_npz(
    model,
    npz_path: str | Path,
    normalizer: FeatureNormalizer,
    schema: dict[str, list[str]],
    history: int,
    horizon: int,
    device: torch.device,
    start_date: str | None = None,
) -> pd.DataFrame:
    with np.load(npz_path) as source:
        data = {name: source[name] for name in source.files}
    dates = data["dates"].astype("datetime64[D]")
    if start_date:
        indices = np.flatnonzero(dates == np.datetime64(start_date, "D"))
        if not len(indices):
            raise ValueError(f"start date {start_date} is not present in {npz_path}")
        start = int(indices[0])
    else:
        domains = tuple(key for key in ("dssat", "wofost", "aquacrop") if key in schema)
        crop_observed = np.logical_or.reduce([data[f"{key}_mask"].any(axis=1) for key in domains])
        observed_indices = np.flatnonzero(crop_observed)
        candidate = int(observed_indices[-1] + 1) if len(observed_indices) else len(dates) - horizon
        start = candidate if candidate + horizon <= len(dates) else len(dates) - horizon
    if start < history or start + horizon > len(dates):
        raise ValueError("Selected forecast window lacks sufficient history or future action rows")

    batch = {}
    domains = tuple(key for key in ("dssat", "wofost", "aquacrop") if key in schema)
    for key in (*domains, "soil"):
        values = data[key][start - history : start]
        mask = data[f"{key}_mask"][start - history : start]
        batch[f"{key}_history"] = torch.from_numpy(normalizer.transform(key, values, mask)).unsqueeze(0)
        batch[f"{key}_history_mask"] = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0)
    actions = data["action"][start : start + horizon]
    action_mask = data["action_mask"][start : start + horizon]
    batch["action_future"] = torch.from_numpy(normalizer.transform("action", actions, action_mask)).unsqueeze(0)
    batch["action_future_mask"] = torch.from_numpy(action_mask.astype(np.float32)).unsqueeze(0)
    batch = {key: value.to(device) for key, value in batch.items()}
    with torch.no_grad():
        output = model(batch)
    result = pd.DataFrame({"date": dates[start : start + horizon].astype(str)})
    for domain in domains:
        values = normalizer.inverse(
            domain, output[domain].squeeze(0).cpu().numpy()
        )
        for idx, name in enumerate(schema[domain]):
            result[f"{domain.upper()}__{name}"] = values[:, idx]
    return result
