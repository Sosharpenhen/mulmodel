from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from cropfusion.baselines.models import build_baseline
from cropfusion.baselines.training import BaselineTrainer, dataloader_config, load_baseline_config
from cropfusion.config import load_config
from cropfusion.data.dataset import create_dataloaders
from cropfusion.training import seed_everything


DEFAULT_CONFIGS = {
    "patchtst": "configs/baselines/patchtst.yaml",
    "dlinear": "configs/baselines/dlinear.yaml",
    "gru": "configs/baselines/gru.yaml",
    "mean_fusion": "configs/baselines/y2009_2013_mean_fusion.yaml",
    "static_fusion": "configs/baselines/y2009_2013_static_fusion.yaml",
    "gated_fusion": "configs/baselines/y2009_2013_gated_fusion.yaml",
    "rssm": "configs/baselines/rssm.yaml",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a comparison model on exactly the same CropFusion split"
    )
    parser.add_argument("--config", default="configs/default.yaml", help="Unchanged data config")
    parser.add_argument("--model", choices=sorted(DEFAULT_CONFIGS), required=True)
    parser.add_argument("--baseline-config", default=None)
    parser.add_argument("--run-dir", default=None)
    args = parser.parse_args()

    base_cfg = load_config(args.config)
    baseline_path = args.baseline_config or DEFAULT_CONFIGS[args.model]
    baseline_cfg = load_baseline_config(baseline_path)
    if baseline_cfg["name"].lower() != args.model:
        raise ValueError(
            f"--model {args.model} conflicts with baseline config name {baseline_cfg['name']}"
        )
    seed_everything(int(base_cfg["training"]["seed"]))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(
        args.run_dir
        or Path(base_cfg["training"]["output_dir"]) / "baselines" / f"{args.model}_{stamp}"
    )
    loader_cfg = dataloader_config(base_cfg, baseline_cfg)
    loaders, normalizer, schema = create_dataloaders(
        loader_cfg, run_dir / "normalizer.json", show_progress=True
    )
    print("windows:", {name: len(loader.dataset) for name, loader in loaders.items()})
    model = build_baseline(schema, base_cfg["data"], baseline_cfg)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"parameters: {parameter_count:,}")
    result = BaselineTrainer(
        model, base_cfg, baseline_cfg, loaders, normalizer, schema, run_dir
    ).fit()
    print(f"Training result: {result}")
    print(f"Final checkpoint: {run_dir / 'model.pt'}")


if __name__ == "__main__":
    main()
