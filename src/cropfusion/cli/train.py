from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import torch

from cropfusion.config import load_config
from cropfusion.data.dataset import create_dataloaders
from cropfusion.models.fusion import build_model
from cropfusion.training import Trainer, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the cotton fusion model")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--stage", choices=["alignment", "soil", "transition", "finetune", "all"], default="all"
    )
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--resume", default=None, help="Checkpoint whose weights are loaded before training")
    args = parser.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg["training"]["seed"])
    run_dir = Path(args.run_dir or Path(cfg["training"]["output_dir"]) / datetime.now().strftime("%Y%m%d_%H%M%S"))
    loaders, normalizer, schema = create_dataloaders(cfg, run_dir / "normalizer.json")
    print("windows:", {name: len(loader.dataset) for name, loader in loaders.items()})
    model = build_model(schema, cfg)
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
    Trainer(model, cfg, loaders, normalizer, schema, run_dir).fit(args.stage)
    print(f"Final checkpoint: {run_dir / 'model.pt'}")


if __name__ == "__main__":
    main()

