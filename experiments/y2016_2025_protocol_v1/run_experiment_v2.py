from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch

from cropfusion.baselines.models import build_baseline
from cropfusion.baselines.training import BaselineTrainer, dataloader_config, load_baseline_config
from cropfusion.config import load_config
from cropfusion.data.dataset import create_dataloaders
from cropfusion.models.fusion import build_model
from cropfusion.training import Trainer, seed_everything


FUSION_VARIANTS = {
    "private_context",
    "no_aquacrop",
    "no_mechanistic",
    "static_soil",
    "no_private_context",
    "equal_fusion",
}


def attach_normalized_forecast_bounds(cfg: dict, normalizer, schema: dict) -> None:
    """Convert configured physical bounds to the normalized decoder space."""
    physical = cfg["model"].get("forecast_physical_bounds", {})
    normalized = {}
    for domain, domain_bounds in physical.items():
        if domain not in schema:
            continue
        stats = normalizer.stats[domain]
        names = schema[domain]
        converted = {}
        for name, pair in domain_bounds.items():
            if name not in names:
                raise ValueError(f"Unknown bounded feature: {domain}.{name}")
            index = names.index(name)
            mean = float(stats["mean"][index])
            scale = float(stats["std"][index]) + normalizer.eps
            lo, hi = pair
            converted[name] = [
                None if lo is None else (float(lo) - mean) / scale,
                None if hi is None else (float(hi) - mean) / scale,
            ]
        normalized[domain] = converted
    cfg["model"]["forecast_normalized_bounds"] = normalized


def warm_start_model(model, schema: dict, checkpoint_path: str) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("schema") != schema:
        raise ValueError("Warm-start checkpoint schema does not match current schema")
    incompatible = model.load_state_dict(checkpoint["model"], strict=False)
    allowed_missing = (
        "forecast_direct_decoders.",
        "forecast_direct_private_decoders.",
    )
    unexpected = list(incompatible.unexpected_keys)
    disallowed_missing = [
        key for key in incompatible.missing_keys
        if not key.startswith(allowed_missing)
    ]
    if unexpected or disallowed_missing:
        raise RuntimeError(
            f"Unsafe warm start: missing={disallowed_missing}, unexpected={unexpected}"
        )
    return {
        "checkpoint": str(Path(checkpoint_path).resolve()),
        "source_stage": checkpoint.get("stage"),
        "source_epoch": checkpoint.get("epoch"),
        "missing_new_parameters": list(incompatible.missing_keys),
    }


def translate_paths(value):
    # Public release accepts paths supplied by the user without cluster-specific rewriting.
    return value


def apply_variant(cfg: dict, variant: str) -> None:
    if variant not in FUSION_VARIANTS:
        raise ValueError(f"Unsupported fusion variant: {variant}")
    if variant == "no_mechanistic":
        cfg["training"]["loss_weights"]["mechanistic"] = 0.0
    elif variant == "static_soil":
        cfg["model"]["dynamic_soil"] = False
        cfg["training"]["loss_weights"]["forecast_soil"] = 0.0
    elif variant == "no_private_context":
        cfg["model"]["private_forecast_context"] = False
    elif variant == "equal_fusion":
        cfg["model"]["learned_fusion"] = False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=("fusion", "baseline"), required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--model-seed", type=int, required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--baseline-config", default="-")
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Refusing to reuse non-empty run directory: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = translate_paths(load_config(args.config))
    split_seed = int(cfg["training"]["seed"])
    cfg["training"]["split_seed"] = split_seed
    cfg["training"]["model_seed"] = int(args.model_seed)
    cfg["training"]["output_dir"] = str(run_dir)

    metadata = {
        "kind": args.kind,
        "variant": args.variant,
        "split_seed": split_seed,
        "model_seed": int(args.model_seed),
        "base_config": str(Path(args.config).resolve()),
    }
    if args.kind == "fusion":
        apply_variant(cfg, args.variant)
        loaders, normalizer, full_schema = create_dataloaders(
            cfg, run_dir / "normalizer.json", show_progress=True
        )
        schema = deepcopy(full_schema)
        if args.variant == "no_aquacrop":
            schema.pop("aquacrop", None)
            metadata["ablation_definition"] = "DSSAT+WOFOST only; AquaCrop excluded from schema and objectives"
        attach_normalized_forecast_bounds(cfg, normalizer, schema)
        seed_everything(int(args.model_seed))
        model = build_model(schema, cfg)
        warm_start = cfg["training"].get("warm_start_checkpoint")
        if warm_start:
            metadata["warm_start"] = warm_start_model(model, schema, warm_start)
        metadata["parameter_count"] = sum(p.numel() for p in model.parameters())
        metadata["sequence_counts"] = {name: len(loader.dataset.records) for name, loader in loaders.items()}
        metadata["window_counts"] = {name: len(loader.dataset) for name, loader in loaders.items()}
        (run_dir / "experiment_metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        Trainer(model, cfg, loaders, normalizer, schema, run_dir).fit("all")
    else:
        if args.baseline_config == "-":
            raise ValueError("baseline requires --baseline-config")
        baseline_cfg = load_baseline_config(args.baseline_config)
        if str(baseline_cfg["name"]).lower() != args.variant:
            raise ValueError(f"Baseline name mismatch: {baseline_cfg['name']} vs {args.variant}")
        loader_cfg = dataloader_config(cfg, baseline_cfg)
        loaders, normalizer, schema = create_dataloaders(
            loader_cfg, run_dir / "normalizer.json", show_progress=True
        )
        seed_everything(int(args.model_seed))
        model = build_baseline(schema, loader_cfg["data"], baseline_cfg)
        metadata["baseline_config"] = str(Path(args.baseline_config).resolve())
        metadata["parameter_count"] = sum(p.numel() for p in model.parameters())
        metadata["sequence_counts"] = {name: len(loader.dataset.records) for name, loader in loaders.items()}
        metadata["window_counts"] = {name: len(loader.dataset) for name, loader in loaders.items()}
        (run_dir / "experiment_metadata.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        BaselineTrainer(
            model, loader_cfg, baseline_cfg, loaders, normalizer, schema, run_dir
        ).fit()
    print(f"Completed checkpoint: {run_dir / 'model.pt'}")


if __name__ == "__main__":
    main()
