from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from tqdm import tqdm

from .config import save_config
from .data.normalization import FeatureNormalizer
from .losses import corrupt_mask, masked_mse
from .models.fusion import CropFusionModel


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def set_trainable(model: CropFusionModel, stage: str) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = stage == "finetune"
    modules: list[nn.Module] = []
    if stage == "alignment":
        modules = [model.dssat_encoder, model.wofost_encoder, model.crop_decoder]
        if model.aquacrop_encoder is not None:
            modules.append(model.aquacrop_encoder)
        modules.extend(model.private_decoders.values())
    elif stage == "soil":
        modules = [model.soil_autoencoder]
    elif stage == "transition":
        modules = [model.transition]
        if model.soil_transition is not None:
            modules.append(model.soil_transition)
        modules.extend(model.fusion_gates.values())
        if model.forecast_residual_decoder is not None:
            modules.append(model.forecast_residual_decoder)
        modules.extend(model.forecast_private_decoders.values())
        modules.extend(model.forecast_direct_decoders.values())
        modules.extend(model.forecast_direct_private_decoders.values())
    elif stage == "direct":
        modules.extend(model.forecast_direct_decoders.values())
        modules.extend(model.forecast_direct_private_decoders.values())
    elif stage != "finetune":
        raise ValueError(f"Unknown training stage: {stage}")
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad = True


class Trainer:
    def __init__(
        self,
        model: CropFusionModel,
        cfg: dict[str, Any],
        loaders: dict,
        normalizer: FeatureNormalizer,
        schema: dict[str, list[str]],
        run_dir: str | Path,
    ):
        self.model = model
        self.cfg = cfg
        self.loaders = loaders
        self.normalizer = normalizer
        self.schema = schema
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.device = resolve_device(cfg["training"].get("device", "auto"))
        self.model.to(self.device)
        normalizer.save(self.run_dir / "normalizer.json")
        save_config(cfg, self.run_dir / "config.yaml")

    def alignment_loss(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        probability = self.cfg["training"].get("input_mask_probability", 0.15)
        values = {key: batch[f"{key}_history"] for key in self.model.crop_domains}
        masks = {key: batch[f"{key}_history_mask"] for key in self.model.crop_domains}
        encoded = {
            key: self.model.encode_domain(
                key, values[key], corrupt_mask(masks[key], probability)
            )
            for key in self.model.crop_domains
        }
        latents = {key: pair[0] for key, pair in encoded.items()}
        private = {key: pair[1] for key, pair in encoded.items()}
        reconstructions = {
            source: dict(zip(self.model.crop_domains, self.model.crop_decoder.split(
                self.model.crop_decoder(latent)
            )))
            for source, latent in latents.items()
        }
        if self.model.private_latent_dim:
            self_loss = sum(
                masked_mse(
                    self.model.private_reconstruct(key, latents[key], private[key]),
                    values[key],
                    masks[key],
                )
                for key in self.model.crop_domains
            )
        else:
            self_loss = sum(
                masked_mse(reconstructions[key][key], values[key], masks[key])
                for key in self.model.crop_domains
            )
        cross_loss = values["dssat"].new_zeros(())
        latent_loss = values["dssat"].new_zeros(())
        latent_weight_sum = 0.0
        cross_weights = self.cfg["training"].get("cross_domain_weights", {})
        latent_weights = self.cfg["training"].get("latent_pair_weights", {})
        domains = self.model.crop_domains
        for source in domains:
            source_available = masks[source].any(-1, keepdim=True).to(masks[source].dtype)
            for target in domains:
                if source != target:
                    pair_weight = float(
                        cross_weights.get(f"{source}_to_{target}", 1.0)
                    )
                    cross_loss = cross_loss + pair_weight * masked_mse(
                        reconstructions[source][target],
                        values[target],
                        masks[target] * source_available,
                    )
            for target in domains[domains.index(source) + 1:]:
                pair_name = "_".join(sorted((source, target)))
                pair_weight = float(latent_weights.get(pair_name, 1.0))
                paired = (masks[source].any(-1) & masks[target].any(-1)).to(values[source].dtype)
                error = ((latents[source] - latents[target]) ** 2).mean(-1)
                latent_loss = latent_loss + pair_weight * (
                    (error * paired).sum() / paired.sum().clamp_min(1.0)
                )
                latent_weight_sum += pair_weight
        latent_loss = latent_loss / max(latent_weight_sum, 1.0)
        private_loss = values["dssat"].new_zeros(())
        if self.model.private_latent_dim:
            for domain in domains:
                observed = masks[domain].any(-1).reshape(-1).bool()
                shared_flat = latents[domain].reshape(-1, latents[domain].shape[-1])[observed]
                private_flat = private[domain].reshape(-1, private[domain].shape[-1])[observed]
                if shared_flat.shape[0] > 1:
                    shared_flat = shared_flat - shared_flat.mean(0, keepdim=True)
                    private_flat = private_flat - private_flat.mean(0, keepdim=True)
                    covariance = shared_flat.transpose(0, 1) @ private_flat
                    covariance = covariance / (shared_flat.shape[0] - 1)
                    private_loss = private_loss + covariance.square().mean()
            private_loss = private_loss / len(domains)
        weights = self.cfg["training"]["loss_weights"]
        total = (
            weights["self_reconstruction"] * self_loss
            + weights["cross_reconstruction"] * cross_loss
            + weights["latent_alignment"] * latent_loss
            + weights.get("private_independence", 0.0) * private_loss
        )
        return total, {
            "self": self_loss.item(),
            "cross": cross_loss.item(),
            "latent": latent_loss.item(),
            "private_independence": private_loss.item(),
        }

    def soil_loss(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
        values, mask = batch["soil_history"], batch["soil_history_mask"]
        input_mask = corrupt_mask(mask, self.cfg["training"].get("input_mask_probability", 0.15))
        _, reconstruction = self.model.soil_autoencoder(values, input_mask)
        loss = masked_mse(reconstruction, values, mask)
        return loss, {"soil_reconstruction": loss.item()}

    def _physical(self, key: str, values: torch.Tensor) -> torch.Tensor:
        stats = self.normalizer.stats[key]
        mean = values.new_tensor(stats["mean"])
        std = values.new_tensor(stats["std"])
        return values * (std + self.normalizer.eps) + mean

    def forecast_output_loss(
        self,
        predictions: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Use robust absolute-value loss for flux/stress heads and MSE for states."""
        reference = next(iter(predictions.values()))
        total = reference.new_zeros(())
        beta = max(float(self.cfg["training"].get("direct_loss_beta", 0.5)), 1e-6)
        boundary_weight = max(
            float(self.cfg["training"].get("stress_boundary_weight", 1.0)), 1.0
        )
        transition_weight = max(
            float(self.cfg["training"].get("stress_transition_weight", 1.0)), 1.0
        )
        transition_threshold = max(
            float(self.cfg["training"].get("stress_transition_threshold", 0.05)),
            0.0,
        )
        for domain, prediction in predictions.items():
            target = batch[f"{domain}_future"]
            weights = batch[f"{domain}_future_mask"].to(prediction.dtype).clone()
            squared = (prediction - target).square()
            robust = F.smooth_l1_loss(prediction, target, reduction="none", beta=beta)
            direct = self.model.forecast_direct_mask(domain).view(1, 1, -1)
            element_loss = torch.where(direct, robust, squared)

            if domain == "wofost" and "RFTRA" in self.schema[domain]:
                index = self.schema[domain].index("RFTRA")
                physical_target = self._physical(domain, target)[..., index]
                boundary = (physical_target <= 1e-6) | (physical_target >= 1.0 - 1e-6)
                weights[..., index] = weights[..., index] * torch.where(
                    boundary,
                    weights.new_tensor(boundary_weight),
                    weights.new_tensor(1.0),
                )
                if transition_weight > 1.0:
                    history = self._physical(
                        domain, batch[f"{domain}_history"]
                    )[..., index]
                    history_mask = batch[f"{domain}_history_mask"][..., index].bool()
                    last_history = self.model._last_observed(
                        history.unsqueeze(-1), history_mask.unsqueeze(-1)
                    ).squeeze(-1)
                    previous = torch.cat(
                        [last_history[:, None], physical_target[:, :-1]], dim=1
                    )
                    future_valid = batch[f"{domain}_future_mask"][..., index].bool()
                    previous_valid = torch.cat(
                        [history_mask.any(dim=1, keepdim=True), future_valid[:, :-1]],
                        dim=1,
                    )
                    transition = (
                        (physical_target - previous).abs() >= transition_threshold
                    ) & future_valid & previous_valid
                    weights[..., index] = weights[..., index] * torch.where(
                        transition,
                        weights.new_tensor(transition_weight),
                        weights.new_tensor(1.0),
                    )
            total = total + (element_loss * weights).sum() / weights.sum().clamp_min(1.0)
        return total

    def mechanistic_loss(
        self,
        crop_predictions: dict[str, torch.Tensor],
        soil_prediction: torch.Tensor | None,
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        reference = next(iter(crop_predictions.values()))
        nonnegative = reference.new_zeros(())
        monotonic = reference.new_zeros(())
        bounds = reference.new_zeros(())
        count_nonnegative = count_monotonic = count_bounds = 0

        nonnegative_names = {
            "dssat": {"LAID", "LWAD", "SWAD", "GWAD", "RWAD", "CWAD", "HIAD", "RDPD"},
            "wofost": {"TAGP", "TWSO", "TWST", "TWLV", "TWRT", "DMI", "LAI", "GASS"},
            "aquacrop": {
                "gdd", "gdd_cum", "z_root", "canopy_cover", "canopy_cover_ns",
                "biomass", "biomass_ns", "harvest_index", "harvest_index_adj",
                "DryYield", "FreshYield", "YieldPot",
            },
        }
        monotonic_names = {
            # Yield outputs can decline in the aligned AquaCrop target series;
            # retain monotonic penalties only for variables verified as cumulative.
            "aquacrop": {"gdd_cum", "z_root"}
        }
        for domain, prediction in crop_predictions.items():
            physical = self._physical(domain, prediction)
            stats = self.normalizer.stats[domain]
            for index, name in enumerate(self.schema[domain]):
                scale = max(float(stats["std"][index]), 1.0)
                values = physical[..., index]
                if name in nonnegative_names.get(domain, set()):
                    nonnegative = nonnegative + (torch.relu(-values) / scale).square().mean()
                    count_nonnegative += 1
                if name in monotonic_names.get(domain, set()) and values.shape[1] > 1:
                    monotonic = monotonic + (
                        torch.relu(values[:, :-1] - values[:, 1:]) / scale
                    ).square().mean()
                    count_monotonic += 1
                if domain == "aquacrop" and name in {"canopy_cover", "canopy_cover_ns"}:
                    bounds = bounds + torch.relu(-values).square().mean()
                    bounds = bounds + torch.relu(values - 1.0).square().mean()
                    count_bounds += 1
                if domain == "wofost" and name == "RFTRA":
                    bounds = bounds + torch.relu(-values).square().mean()
                    bounds = bounds + torch.relu(values - 1.0).square().mean()
                    count_bounds += 1
        nonnegative = nonnegative / max(count_nonnegative, 1)
        monotonic = monotonic / max(count_monotonic, 1)
        bounds = bounds / max(count_bounds, 1)

        water_balance = reference.new_zeros(())
        required = [
            "water_flux__Wr", "water_flux__Infl", "water_flux__CR",
            "water_flux__GwIn", "water_flux__Runoff", "water_flux__DeepPerc",
            "water_flux__TileDrain", "water_flux__Es", "water_flux__Tr",
        ]
        soil_names = self.schema.get("soil", [])
        if soil_prediction is not None and all(name in soil_names for name in required):
            soil_physical = self._physical("soil", soil_prediction)
            index = {name: soil_names.index(name) for name in required}
            wr = soil_physical[..., index["water_flux__Wr"]]
            previous_soil = self._physical("soil", batch["soil_history"][:, -1])
            previous_wr = previous_soil[..., index["water_flux__Wr"]]
            delta = torch.cat([wr[:, :1] - previous_wr[:, None], wr[:, 1:] - wr[:, :-1]], dim=1)
            inputs = (
                soil_physical[..., index["water_flux__Infl"]]
                + soil_physical[..., index["water_flux__CR"]]
                + soil_physical[..., index["water_flux__GwIn"]]
            )
            outputs = (
                soil_physical[..., index["water_flux__Runoff"]]
                + soil_physical[..., index["water_flux__DeepPerc"]]
                + soil_physical[..., index["water_flux__TileDrain"]]
                + soil_physical[..., index["water_flux__Es"]]
                + soil_physical[..., index["water_flux__Tr"]]
            )
            scale = float(self.cfg["training"].get("water_balance_scale_mm", 100.0))
            residual = (delta - (inputs - outputs)) / max(scale, 1e-6)
            first_valid = batch["soil_history_mask"][:, -1, index["water_flux__Wr"]]
            valid = torch.cat(
                [first_valid[:, None], torch.ones_like(residual[:, 1:])], dim=1
            ).to(residual.dtype)
            water_balance = (residual.square() * valid).sum() / valid.sum().clamp_min(1.0)

        weights = self.cfg["training"].get("mechanistic_weights", {})
        total = (
            float(weights.get("nonnegative", 1.0)) * nonnegative
            + float(weights.get("monotonic", 1.0)) * monotonic
            + float(weights.get("bounds", 1.0)) * bounds
            + float(weights.get("water_balance", 1.0)) * water_balance
        )
        return total, {
            "nonnegative": nonnegative.item(),
            "monotonic": monotonic.item(),
            "bounds": bounds.item(),
            "water_balance": water_balance.item(),
        }

    def forecast_loss(
        self, batch: dict[str, torch.Tensor], teacher_forcing: float
    ) -> tuple[torch.Tensor, dict[str, float]]:
        def encoded(suffix: str):
            args = [
                batch[f"dssat_{suffix}"], batch[f"dssat_{suffix}_mask"],
                batch[f"wofost_{suffix}"], batch[f"wofost_{suffix}_mask"],
            ]
            if self.model.aquacrop_encoder is not None:
                args.extend([
                    batch[f"aquacrop_{suffix}"], batch[f"aquacrop_{suffix}_mask"]
                ])
            return self.model.encode_crop(*args)[0]
        history = encoded("history")
        soil = self.model.soil_autoencoder.encode(batch["soil_history"], batch["soil_history_mask"])
        target_latent = encoded("future")
        predicted_soil_latent = None
        if self.model.soil_transition is not None:
            predicted_latent, predicted_soil_latent = self.model.rollout(
                history,
                soil,
                batch["action_future"],
                batch["action_future_mask"],
                target_latent.detach(),
                teacher_forcing,
                return_soil=True,
            )
            predicted_soil = self.model.decode_soil(predicted_soil_latent)
        else:
            predicted_latent = self.model.rollout(
                history,
                soil,
                batch["action_future"],
                batch["action_future_mask"],
                target_latent.detach(),
                teacher_forcing,
            )
            predicted_soil = None
        histories = {key: batch[f"{key}_history"] for key in self.model.crop_domains}
        history_masks = {
            key: batch[f"{key}_history_mask"] for key in self.model.crop_domains
        }
        decoded = dict(
            zip(
                self.model.crop_domains,
                self.model.decode_forecast(
                    predicted_latent,
                    histories,
                    history_masks,
                    soil_latents=predicted_soil_latent,
                )[1:],
            )
        )
        output_loss = self.forecast_output_loss(decoded, batch)
        increment_loss = predicted_latent.new_zeros(())
        persistence_loss = predicted_latent.new_zeros(())
        persistence_floor = float(
            self.cfg["training"].get("persistence_loss_floor", 0.05)
        )
        for key in self.model.crop_domains:
            target = batch[f"{key}_future"]
            mask = batch[f"{key}_future_mask"]
            anchor = self.model._last_observed(histories[key], history_masks[key])
            anchor_mask = history_masks[key].any(dim=1)
            predicted_previous = torch.cat(
                [anchor.unsqueeze(1), decoded[key][:, :-1]], dim=1
            )
            target_previous = torch.cat(
                [anchor.unsqueeze(1), target[:, :-1]], dim=1
            )
            previous_mask = torch.cat(
                [anchor_mask.unsqueeze(1), mask[:, :-1]], dim=1
            )
            direct = self.model.forecast_direct_mask(key).view(1, 1, -1)
            increment_mask = mask.bool() & previous_mask.bool() & ~direct
            increment_loss = increment_loss + masked_mse(
                decoded[key] - predicted_previous,
                target - target_previous,
                increment_mask,
            )
            model_mse = masked_mse(decoded[key], target, mask)
            persistence = anchor.unsqueeze(1).expand_as(target)
            persistence_mse = masked_mse(persistence, target, mask).detach()
            persistence_loss = persistence_loss + model_mse / persistence_mse.clamp_min(
                persistence_floor
            )
        latent_mask = torch.stack([
            batch[f"{key}_future_mask"].any(-1) for key in self.model.crop_domains
        ]).any(0).to(predicted_latent.dtype)
        latent_error = ((predicted_latent - target_latent.detach()) ** 2).mean(-1)
        latent_loss = (latent_error * latent_mask).sum() / latent_mask.sum().clamp_min(1.0)
        soil_output_loss = predicted_latent.new_zeros(())
        if predicted_soil is not None:
            soil_output_loss = masked_mse(
                predicted_soil, batch["soil_future"], batch["soil_future_mask"]
            )
        mechanism_loss, mechanism_details = self.mechanistic_loss(
            decoded, predicted_soil, batch
        )
        weights = self.cfg["training"]["loss_weights"]
        total = (
            weights["forecast_output"] * output_loss
            + weights.get("forecast_increment", 0.0) * increment_loss
            + weights.get("forecast_persistence", 0.0) * persistence_loss
            + weights["forecast_latent"] * latent_loss
            + weights.get("forecast_soil", 0.0) * soil_output_loss
            + weights.get("mechanistic", 0.0) * mechanism_loss
        )
        return total, {
            "output": output_loss.item(),
            "forecast_increment": increment_loss.item(),
            "forecast_persistence": persistence_loss.item(),
            "forecast_latent": latent_loss.item(),
            "forecast_soil": soil_output_loss.item(),
            "mechanistic": mechanism_loss.item(),
            **mechanism_details,
        }

    def _run_epoch(
        self,
        stage: str,
        loader,
        optimizer: torch.optim.Optimizer | None,
        epoch: int,
        epochs: int,
    ) -> float:
        training = optimizer is not None
        self.model.train(training)
        if training and stage != "finetune":
            active = {
                "alignment": {
                    self.model.dssat_encoder, self.model.wofost_encoder,
                    self.model.crop_decoder,
                    *({self.model.aquacrop_encoder} if self.model.aquacrop_encoder is not None else set()),
                    *set(self.model.private_decoders.values()),
                },
                "soil": {self.model.soil_autoencoder},
                "transition": {
                    self.model.transition,
                    # These frozen decoders remain on the gradient path from
                    # forecast losses back to the transition states. cuDNN RNN
                    # modules cannot backpropagate through outputs produced in
                    # eval mode, even when their parameters do not require grad.
                    self.model.crop_decoder,
                    self.model.soil_autoencoder,
                    *(
                        {self.model.soil_transition}
                        if self.model.soil_transition is not None else set()
                    ),
                    *set(self.model.fusion_gates.values()),
                    *(
                        {self.model.forecast_residual_decoder}
                        if self.model.forecast_residual_decoder is not None
                        else set()
                    ),
                    *set(self.model.forecast_private_decoders.values()),
                            *set(self.model.forecast_direct_decoders.values()),
                            *set(self.model.forecast_direct_private_decoders.values()),
                },
                        "direct": {
                            *set(self.model.forecast_direct_decoders.values()),
                            *set(self.model.forecast_direct_private_decoders.values()),
                        },
            }[stage]
            for module in (
                self.model.dssat_encoder,
                self.model.wofost_encoder,
                *([self.model.aquacrop_encoder] if self.model.aquacrop_encoder is not None else []),
                self.model.crop_decoder,
                *(
                    [self.model.forecast_residual_decoder]
                    if self.model.forecast_residual_decoder is not None
                    else []
                ),
                *list(self.model.private_decoders.values()),
                *list(self.model.forecast_private_decoders.values()),
                        *list(self.model.forecast_direct_decoders.values()),
                        *list(self.model.forecast_direct_private_decoders.values()),
                *list(self.model.fusion_gates.values()),
                self.model.soil_autoencoder,
                self.model.transition,
                *([self.model.soil_transition] if self.model.soil_transition is not None else []),
            ):
                module.train(module in active)
        totals = 0.0
        count = 0
        teacher_start = self.cfg["training"].get("teacher_forcing_start", 1.0)
        teacher_end = self.cfg["training"].get("teacher_forcing_end", 0.0)
        fraction = epoch / max(epochs - 1, 1)
        teacher_forcing = teacher_start + (teacher_end - teacher_start) * fraction if training else 0.0
        context = torch.enable_grad() if training else torch.no_grad()
        with context:
            for batch in tqdm(loader, desc=f"{stage}:{'train' if training else 'val'}", leave=False):
                batch = to_device(batch, self.device)
                if stage == "alignment":
                    loss, _ = self.alignment_loss(batch)
                elif stage == "soil":
                    loss, _ = self.soil_loss(batch)
                else:
                    loss, _ = self.forecast_loss(batch, teacher_forcing)
                if training:
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg["training"]["grad_clip"])
                    optimizer.step()
                totals += loss.item() * batch["dssat_history"].shape[0]
                count += batch["dssat_history"].shape[0]
        return totals / max(count, 1)

    def save_checkpoint(self, path: str | Path, stage: str, epoch: int, score: float) -> None:
        torch.save(
            {
                "model": self.model.state_dict(),
                "schema": self.schema,
                "config": {k: v for k, v in self.cfg.items() if k != "_config_path"},
                "stage": stage,
                "epoch": epoch,
                "score": score,
            },
            path,
        )

    def fit_stage(self, stage: str) -> dict[str, float]:
        set_trainable(self.model, stage)
        stage_cfg = self.cfg["training"]["stages"][stage]
        epochs = int(stage_cfg["epochs"])
        if epochs <= 0:
            return {"best_val": math.nan}
        parameters = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            parameters,
            lr=float(stage_cfg["learning_rate"]),
            weight_decay=float(self.cfg["training"].get("weight_decay", 1e-4)),
        )
        best = math.inf
        history = []
        patience = int(stage_cfg.get("patience", epochs))
        stale = 0
        for epoch in range(epochs):
            train_loss = self._run_epoch(stage, self.loaders["train"], optimizer, epoch, epochs)
            val_loss = self._run_epoch(stage, self.loaders["val"], None, epoch, epochs)
            row = {"epoch": epoch + 1, "train": train_loss, "val": val_loss}
            history.append(row)
            print(json.dumps({"stage": stage, **row}, ensure_ascii=False))
            if val_loss < best:
                best, stale = val_loss, 0
                self.save_checkpoint(self.run_dir / f"best_{stage}.pt", stage, epoch + 1, best)
            else:
                stale += 1
                if stale >= patience:
                    break
        (self.run_dir / f"history_{stage}.json").write_text(
            json.dumps(history, indent=2), encoding="utf-8"
        )
        best_path = self.run_dir / f"best_{stage}.pt"
        if best_path.exists():
            checkpoint = torch.load(best_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(checkpoint["model"])
        self.save_checkpoint(self.run_dir / "model.pt", stage, len(history), best)
        return {"best_val": best}

    def fit(self, requested_stage: str) -> None:
        if requested_stage == "all":
            stages = self.cfg["training"].get(
                "stage_order", ["alignment", "soil", "transition", "finetune"]
            )
        else:
            stages = [requested_stage]
        for stage in stages:
            self.fit_stage(stage)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint.get("model_family") == "baseline":
        from .baselines.models import build_baseline

        model = build_baseline(
            checkpoint["schema"], checkpoint["config"]["data"], checkpoint["baseline_config"]
        )
    else:
        from .models.fusion import build_model

        model = build_model(checkpoint["schema"], checkpoint["config"])
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model, checkpoint
