from __future__ import annotations

import json
import math
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch
import yaml
from tqdm import tqdm

from cropfusion.config import save_config
from cropfusion.data.normalization import FeatureNormalizer
from cropfusion.training import resolve_device, to_device

from .models import ForecastBaseline


def load_baseline_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict) or "name" not in cfg:
        raise ValueError(f"Baseline configuration must contain 'name': {path}")
    if str(cfg["name"]).lower() not in {
        "patchtst",
        "dlinear",
        "gru",
        "rssm",
        "mean_fusion",
        "static_fusion",
        "gated_fusion",
    }:
        raise ValueError(f"Unsupported baseline name: {cfg['name']}")
    training = cfg.get("training", {})
    if int(training.get("epochs", 1)) < 1:
        raise ValueError("baseline training.epochs must be positive")
    return cfg


def dataloader_config(base_cfg: dict[str, Any], baseline_cfg: dict[str, Any]) -> dict[str, Any]:
    """Apply only loader-related overrides without mutating the user's config."""
    cfg = deepcopy(base_cfg)
    baseline_training = baseline_cfg.get("training", {})
    for key in ("batch_size", "num_workers", "pin_memory"):
        if key in baseline_training:
            cfg["training"][key] = baseline_training[key]
    return cfg


class BaselineTrainer:
    def __init__(
        self,
        model: ForecastBaseline,
        base_cfg: dict[str, Any],
        baseline_cfg: dict[str, Any],
        loaders: dict,
        normalizer: FeatureNormalizer,
        schema: dict[str, list[str]],
        run_dir: str | Path,
    ):
        self.model = model
        self.base_cfg = base_cfg
        self.baseline_cfg = baseline_cfg
        self.training_cfg = baseline_cfg.get("training", {})
        self.loaders = loaders
        self.normalizer = normalizer
        self.schema = schema
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        requested_device = self.training_cfg.get(
            "device", base_cfg["training"].get("device", "auto")
        )
        self.device = resolve_device(requested_device)
        self.model.to(self.device)
        normalizer.save(self.run_dir / "normalizer.json")
        save_config(base_cfg, self.run_dir / "data_config.yaml")
        (self.run_dir / "baseline_config.yaml").write_text(
            yaml.safe_dump(baseline_cfg, allow_unicode=True, sort_keys=False), encoding="utf-8"
        )

    def _run_epoch(self, loader, optimizer: torch.optim.Optimizer | None) -> float:
        training = optimizer is not None
        self.model.train(training)
        total = 0.0
        count = 0
        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            for raw in tqdm(
                loader,
                desc=f"{self.baseline_cfg['name']}:{'train' if training else 'val'}",
                leave=False,
            ):
                batch = to_device(raw, self.device)
                loss, _ = self.model.training_loss(batch)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), float(self.training_cfg.get("grad_clip", 1.0))
                    )
                    optimizer.step()
                batch_size = batch["dssat_history"].shape[0]
                total += loss.item() * batch_size
                count += batch_size
        return total / max(count, 1)

    def save_checkpoint(self, path: str | Path, epoch: int, score: float) -> None:
        torch.save(
            {
                "model": self.model.state_dict(),
                "model_family": "baseline",
                "baseline": str(self.baseline_cfg["name"]).lower(),
                "baseline_config": self.baseline_cfg,
                "schema": self.schema,
                "config": {k: v for k, v in self.base_cfg.items() if k != "_config_path"},
                "epoch": epoch,
                "score": score,
            },
            path,
        )

    def fit(self) -> dict[str, float]:
        epochs = int(self.training_cfg.get("epochs", 50))
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(self.training_cfg.get("learning_rate", 1e-3)),
            weight_decay=float(self.training_cfg.get("weight_decay", 1e-4)),
        )
        patience = int(self.training_cfg.get("patience", epochs))
        best = math.inf
        stale = 0
        history = []
        for epoch in range(epochs):
            train_loss = self._run_epoch(self.loaders["train"], optimizer)
            val_loss = self._run_epoch(self.loaders["val"], None)
            row = {"epoch": epoch + 1, "train": train_loss, "val": val_loss}
            history.append(row)
            print(json.dumps({"baseline": self.baseline_cfg["name"], **row}, ensure_ascii=False))
            if val_loss < best:
                best = val_loss
                stale = 0
                self.save_checkpoint(self.run_dir / "model.pt", epoch + 1, best)
            else:
                stale += 1
                if stale >= patience:
                    break
        (self.run_dir / "history.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )
        if not (self.run_dir / "model.pt").exists():
            self.save_checkpoint(self.run_dir / "model.pt", len(history), best)
        return {"best_val": best, "epochs": len(history)}
