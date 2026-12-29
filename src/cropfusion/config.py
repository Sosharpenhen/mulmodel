from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")
    cfg["_config_path"] = str(path.resolve())
    validate_config(cfg)
    return cfg


def save_config(cfg: dict[str, Any], path: str | Path) -> None:
    clean = deepcopy(cfg)
    clean.pop("_config_path", None)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(clean, handle, allow_unicode=True, sort_keys=False)


def validate_config(cfg: dict[str, Any]) -> None:
    for section in ("data", "features", "model", "training"):
        if section not in cfg:
            raise ValueError(f"Missing configuration section: {section}")
    h = int(cfg["data"]["history_length"])
    horizon = int(cfg["data"]["forecast_horizon"])
    if h < 1 or horizon < 1:
        raise ValueError("history_length and forecast_horizon must be positive")
    max_rows = cfg["data"].get("max_rows_per_file")
    if max_rows is not None and int(max_rows) < 1:
        raise ValueError("data.max_rows_per_file must be a positive integer or null")
    max_sequences = cfg["data"].get("max_sequences_per_year")
    if max_sequences is not None and int(max_sequences) < 1:
        raise ValueError("data.max_sequences_per_year must be a positive integer or null")
    if cfg["data"].get("sequence_mode", "directories") not in {"directories", "grouped_rows"}:
        raise ValueError("data.sequence_mode must be 'directories' or 'grouped_rows'")
    if cfg["data"].get("split_group_by") not in {
        None,
        "treatment_id",
        "treatment_signature",
    }:
        raise ValueError(
            "data.split_group_by must be null, 'treatment_id', "
            "or 'treatment_signature'"
        )
    if "aquacrop" in cfg["features"]:
        if "aquacrop_growth" not in cfg["data"].get("files", {}):
            raise ValueError(
                "features.aquacrop requires data.files.aquacrop_growth"
            )
        missing_roots = [
            root.get("year") for root in cfg["data"].get("roots", [])
            if "aquacrop_path" not in root
        ]
        if missing_roots and not cfg["data"].get("manifest"):
            raise ValueError(
                f"AquaCrop roots missing aquacrop_path for years: {missing_roots}"
            )
    ratios = cfg["data"].get("split", {})
    total = sum(float(ratios.get(k, 0.0)) for k in ("train", "val", "test"))
    if abs(total - 1.0) > 1e-6:
        raise ValueError("data.split train/val/test ratios must sum to 1")
