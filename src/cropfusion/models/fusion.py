from __future__ import annotations

import torch
from torch import nn

from .components import (
    JointCropDecoder,
    LatentTransition,
    MaskedFeatureEncoder,
    SharedPrivateFeatureEncoder,
    SoilLatentTransition,
    SoilSequenceAutoencoder,
    make_mlp,
)


class CropFusionModel(nn.Module):
    def __init__(
        self,
        dimensions: dict[str, int],
        cfg: dict,
        schema: dict[str, list[str]] | None = None,
    ):
        super().__init__()
        latent = int(cfg["crop_latent_dim"])
        self._crop_latent_dim = latent
        self.private_latent_dim = int(cfg.get("private_latent_dim", 0))
        self.learned_fusion = bool(cfg.get("learned_fusion", False))
        self.residual_forecast = bool(cfg.get("residual_forecast", False))
        self.separate_direct_forecast_head = bool(
            cfg.get("separate_direct_forecast_head", False)
        )
        self.direct_forecast_soil_context = bool(
            cfg.get("direct_forecast_soil_context", False)
        )
        # Ablation switch: retain the soil encoder, transition module, and
        # direct-head input width while holding the rollout soil state fixed.
        self.freeze_soil_rollout = bool(cfg.get("freeze_soil_rollout", False))
        if self.direct_forecast_soil_context and not self.separate_direct_forecast_head:
            raise ValueError(
                "model.direct_forecast_soil_context requires "
                "model.separate_direct_forecast_head=true"
            )
        if self.direct_forecast_soil_context and not cfg.get("dynamic_soil", False):
            raise ValueError(
                "model.direct_forecast_soil_context requires model.dynamic_soil=true"
            )
        self.private_forecast_context = bool(
            cfg.get("private_forecast_context", False)
        )
        self.private_residual_scale = float(cfg.get("private_residual_scale", 0.25))
        if self.private_residual_scale < 0.0:
            raise ValueError("model.private_residual_scale must be nonnegative")
        if self.private_forecast_context and not self.residual_forecast:
            raise ValueError(
                "model.private_forecast_context requires model.residual_forecast=true"
            )
        if self.private_forecast_context and not self.private_latent_dim:
            raise ValueError(
                "model.private_forecast_context requires model.private_latent_dim > 0"
            )
        hidden = int(cfg["hidden_dim"])
        layers = int(cfg["mlp_layers"])
        dropout = float(cfg["dropout"])

        def encoder(width: int) -> nn.Module:
            if self.private_latent_dim:
                return SharedPrivateFeatureEncoder(
                    width, hidden, latent, self.private_latent_dim, layers, dropout
                )
            return MaskedFeatureEncoder(width, hidden, latent, layers, dropout)

        self.dssat_encoder = encoder(dimensions["dssat"])
        self.wofost_encoder = encoder(dimensions["wofost"])
        self.aquacrop_encoder = (
            encoder(dimensions["aquacrop"]) if dimensions.get("aquacrop", 0) else None
        )
        self.crop_domains = (
            ("dssat", "wofost", "aquacrop")
            if self.aquacrop_encoder is not None
            else ("dssat", "wofost")
        )
        direct_features = cfg.get("forecast_direct_features", {})
        if direct_features and schema is None:
            raise ValueError(
                "model.forecast_direct_features requires the feature schema"
            )
        for domain in self.crop_domains:
            names = list(schema[domain]) if schema is not None else []
            requested = set(direct_features.get(domain, []))
            unknown = requested.difference(names)
            if unknown:
                raise ValueError(
                    f"Unknown direct forecast features for {domain}: {sorted(unknown)}"
                )
            mask = torch.tensor(
                [name in requested for name in names]
                if names
                else [False] * dimensions[domain],
                dtype=torch.bool,
            )
            self.register_buffer(
                f"_forecast_direct_mask_{domain}", mask, persistent=False
            )
        normalized_bounds = cfg.get("forecast_normalized_bounds", {})
        if normalized_bounds and schema is None:
            raise ValueError(
                "model.forecast_normalized_bounds requires the feature schema"
            )
        for domain in self.crop_domains:
            names = list(schema[domain]) if schema is not None else []
            bounds = normalized_bounds.get(domain, {})
            unknown = set(bounds).difference(names)
            if unknown:
                raise ValueError(
                    f"Unknown bounded forecast features for {domain}: {sorted(unknown)}"
                )
            lower = torch.full((dimensions[domain],), -torch.inf)
            upper = torch.full((dimensions[domain],), torch.inf)
            for index, name in enumerate(names):
                if name not in bounds:
                    continue
                lo, hi = bounds[name]
                if lo is not None:
                    lower[index] = float(lo)
                if hi is not None:
                    upper[index] = float(hi)
                if lower[index] > upper[index]:
                    raise ValueError(f"Invalid normalized bounds for {domain}.{name}")
            self.register_buffer(
                f"_forecast_lower_bound_{domain}", lower, persistent=False
            )
            self.register_buffer(
                f"_forecast_upper_bound_{domain}", upper, persistent=False
            )
        self.crop_decoder = JointCropDecoder(
            latent,
            hidden,
            dimensions["dssat"],
            dimensions["wofost"],
            layers,
            dropout,
            dimensions.get("aquacrop", 0),
        )
        self.forecast_residual_decoder = None
        if self.residual_forecast:
            self.forecast_residual_decoder = JointCropDecoder(
                latent,
                hidden,
                dimensions["dssat"],
                dimensions["wofost"],
                layers,
                dropout,
                dimensions.get("aquacrop", 0),
            )
            # Start exactly at the persistence forecast. The transition stages
            # then learn daily corrections instead of first having to unlearn a
            # random absolute-state decoder.
            for domain in self.crop_domains:
                decoder = getattr(self.forecast_residual_decoder, f"{domain}_decoder")
                nn.init.zeros_(decoder[-1].weight)
                nn.init.zeros_(decoder[-1].bias)
        self.forecast_direct_decoders = nn.ModuleDict()
        if self.separate_direct_forecast_head:
            if not self.residual_forecast:
                raise ValueError(
                    "model.separate_direct_forecast_head requires residual_forecast=true"
                )
            for domain in self.crop_domains:
                if self.forecast_direct_mask(domain).any():
                    direct_width = latent
                    if self.direct_forecast_soil_context:
                        direct_width += int(cfg["soil_latent_dim"])
                    decoder = make_mlp(
                        direct_width, hidden, dimensions[domain], layers, dropout
                    )
                    nn.init.zeros_(decoder[-1].weight)
                    nn.init.zeros_(decoder[-1].bias)
                    self.forecast_direct_decoders[domain] = decoder
        self.private_decoders = nn.ModuleDict()
        if self.private_latent_dim:
            for domain in self.crop_domains:
                self.private_decoders[domain] = make_mlp(
                    latent + self.private_latent_dim,
                    hidden,
                    dimensions[domain],
                    layers,
                    dropout,
                )
        self.forecast_private_decoders = nn.ModuleDict()
        if self.private_forecast_context:
            for domain in self.crop_domains:
                decoder = make_mlp(
                    latent + self.private_latent_dim,
                    hidden,
                    dimensions[domain],
                    layers,
                    dropout,
                )
                # Preserve the residual model's persistence initialization.
                nn.init.zeros_(decoder[-1].weight)
                nn.init.zeros_(decoder[-1].bias)
                self.forecast_private_decoders[domain] = decoder
        self.forecast_direct_private_decoders = nn.ModuleDict()
        if self.private_forecast_context and self.separate_direct_forecast_head:
            for domain in self.forecast_direct_decoders:
                direct_private_width = latent + self.private_latent_dim
                if self.direct_forecast_soil_context:
                    direct_private_width += int(cfg["soil_latent_dim"])
                decoder = make_mlp(
                    direct_private_width,
                    hidden,
                    dimensions[domain],
                    layers,
                    dropout,
                )
                nn.init.zeros_(decoder[-1].weight)
                nn.init.zeros_(decoder[-1].bias)
                self.forecast_direct_private_decoders[domain] = decoder
        self.fusion_gates = nn.ModuleDict()
        if self.learned_fusion:
            for domain in self.crop_domains:
                self.fusion_gates[domain] = make_mlp(latent, hidden, 1, 2, dropout)

        self.soil_autoencoder = SoilSequenceAutoencoder(
            dimensions["soil"],
            cfg["soil_hidden_dim"],
            cfg["soil_latent_dim"],
            cfg["soil_layers"],
            dropout,
        )
        self.transition = LatentTransition(
            latent,
            dimensions["action"],
            cfg["soil_latent_dim"],
            cfg["transition_hidden_dim"],
            cfg["transition_layers"],
            dropout,
        )
        self.soil_transition = (
            SoilLatentTransition(
                cfg["soil_latent_dim"],
                latent,
                dimensions["action"],
                int(cfg.get("soil_transition_hidden_dim", cfg["transition_hidden_dim"])),
                dropout,
            )
            if cfg.get("dynamic_soil", False)
            else None
        )

    @property
    def crop_latent_dim(self) -> int:
        return self._crop_latent_dim

    def _encoder(self, domain: str) -> nn.Module:
        return getattr(self, f"{domain}_encoder")

    def forecast_direct_mask(self, domain: str) -> torch.Tensor:
        """Features decoded as absolute daily values instead of accumulated residuals."""
        if domain not in self.crop_domains:
            raise ValueError(f"Unknown crop domain: {domain}")
        return getattr(self, f"_forecast_direct_mask_{domain}")

    def apply_forecast_bounds(
        self, domain: str, values: torch.Tensor
    ) -> torch.Tensor:
        """Apply hard feature bounds expressed in normalized model space."""
        lower = getattr(self, f"_forecast_lower_bound_{domain}")
        upper = getattr(self, f"_forecast_upper_bound_{domain}")
        return torch.maximum(torch.minimum(values, upper), lower)

    def encode_domain(
        self, domain: str, values: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        encoded = self._encoder(domain)(values, mask)
        if self.private_latent_dim:
            shared, private = encoded
            return shared, private
        return encoded, None

    def private_reconstruct(
        self, domain: str, shared: torch.Tensor, private: torch.Tensor
    ) -> torch.Tensor:
        if domain not in self.private_decoders:
            raise ValueError("Private reconstruction requires model.private_latent_dim > 0")
        return self.private_decoders[domain](torch.cat([shared, private], dim=-1))

    def encode_crop(
        self,
        dssat: torch.Tensor,
        dssat_mask: torch.Tensor,
        wofost: torch.Tensor,
        wofost_mask: torch.Tensor,
        aquacrop: torch.Tensor | None = None,
        aquacrop_mask: torch.Tensor | None = None,
        *,
        return_weights: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        values = {"dssat": dssat, "wofost": wofost}
        masks = {"dssat": dssat_mask, "wofost": wofost_mask}
        if self.aquacrop_encoder is not None:
            if aquacrop is None or aquacrop_mask is None:
                raise ValueError("AquaCrop tensors are required by this checkpoint schema")
            values["aquacrop"] = aquacrop
            masks["aquacrop"] = aquacrop_mask

        shared = []
        availability = []
        logits = []
        for domain in self.crop_domains:
            latent, _ = self.encode_domain(domain, values[domain], masks[domain])
            shared.append(latent)
            available = masks[domain].any(dim=-1, keepdim=True).to(latent.dtype)
            availability.append(available)
            if self.learned_fusion:
                logits.append(self.fusion_gates[domain](latent))

        available_stack = torch.stack(availability, dim=0)
        if self.learned_fusion:
            logit_stack = torch.stack(logits, dim=0)
            masked_logits = torch.where(
                available_stack.bool(), logit_stack, torch.full_like(logit_stack, -1e9)
            )
            weights = torch.softmax(masked_logits, dim=0) * available_stack
            weights = weights / weights.sum(dim=0).clamp_min(1.0)
        else:
            weights = available_stack / available_stack.sum(dim=0).clamp_min(1.0)
        fused = (torch.stack(shared, dim=0) * weights).sum(dim=0)
        result: tuple[torch.Tensor, ...] = (fused, *shared)
        return (*result, weights) if return_weights else result

    def decode_crop(self, latent: torch.Tensor) -> tuple[torch.Tensor, ...]:
        joint = self.crop_decoder(latent)
        return (joint, *self.crop_decoder.split(joint))

    @staticmethod
    def _last_observed(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return the last valid value independently for every feature."""
        last = torch.zeros_like(values[:, 0])
        found = torch.zeros_like(mask[:, 0], dtype=torch.bool)
        for step in range(values.shape[1] - 1, -1, -1):
            valid = mask[:, step].bool() & ~found
            last = torch.where(valid, values[:, step], last)
            found |= mask[:, step].bool()
        return last

    def decode_forecast(
        self,
        latent: torch.Tensor,
        histories: dict[str, torch.Tensor],
        history_masks: dict[str, torch.Tensor],
        soil_latents: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Decode absolute states or accumulated daily residuals."""
        if self.forecast_residual_decoder is None:
            return self.decode_crop(latent)
        residual_joint = self.forecast_residual_decoder(latent)
        shared_residuals = dict(
            zip(self.crop_domains, self.forecast_residual_decoder.split(residual_joint))
        )
        residuals = {}
        direct_outputs = {}
        direct_latent = latent
        if self.direct_forecast_soil_context:
            if soil_latents is None:
                raise ValueError(
                    "soil_latents are required when direct_forecast_soil_context=true"
                )
            if soil_latents.shape[:2] != latent.shape[:2]:
                raise ValueError("soil_latents and crop latent must share batch/horizon")
            direct_latent = torch.cat([latent, soil_latents], dim=-1)
        for domain in self.crop_domains:
            shared_residual = shared_residuals[domain]
            expanded_context = None
            if self.private_forecast_context:
                _, private = self.encode_domain(
                    domain, histories[domain], history_masks[domain]
                )
                if private is None:
                    raise RuntimeError(
                        "Private forecast context requires private encoder outputs"
                    )
                step_available = history_masks[domain].any(dim=-1, keepdim=True)
                private_mask = step_available.expand_as(private)
                private_context = self._last_observed(private, private_mask)
                expanded_context = private_context.unsqueeze(1).expand(
                    -1, latent.shape[1], -1
                )
                conditioned = torch.cat([latent, expanded_context], dim=-1)
                private_correction = self.forecast_private_decoders[domain](conditioned)
                residuals[domain] = (
                    shared_residual + self.private_residual_scale * private_correction
                )
            else:
                conditioned = None
                residuals[domain] = shared_residual
            if domain in self.forecast_direct_decoders:
                direct = self.forecast_direct_decoders[domain](direct_latent)
                if expanded_context is not None:
                    direct_conditioned = torch.cat(
                        [direct_latent, expanded_context], dim=-1
                    )
                    correction = self.forecast_direct_private_decoders[domain](
                        direct_conditioned
                    )
                    direct = direct + self.private_residual_scale * correction
                direct_outputs[domain] = direct
            else:
                direct_outputs[domain] = residuals[domain]
        predictions = []
        for domain in self.crop_domains:
            current = self._last_observed(histories[domain], history_masks[domain])
            direct_mask = self.forecast_direct_mask(domain).unsqueeze(0)
            trajectory = []
            paired_outputs = zip(
                residuals[domain].unbind(dim=1),
                direct_outputs[domain].unbind(dim=1),
            )
            for daily_residual, daily_direct in paired_outputs:
                accumulated = current + daily_residual
                current = torch.where(direct_mask, daily_direct, accumulated)
                current = self.apply_forecast_bounds(domain, current)
                trajectory.append(current)
            predictions.append(torch.stack(trajectory, dim=1))
        joint = torch.cat(predictions, dim=-1)
        return (joint, *predictions)

    def rollout(
        self,
        latent_history: torch.Tensor,
        soil_latent: torch.Tensor,
        actions: torch.Tensor,
        action_masks: torch.Tensor,
        teacher_latents: torch.Tensor | None = None,
        teacher_forcing: float = 0.0,
        *,
        return_soil: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        history = latent_history
        current_soil = soil_latent
        crop_predictions = []
        soil_predictions = []
        for step in range(actions.shape[1]):
            next_latent = self.transition(
                history, actions[:, step], action_masks[:, step], current_soil
            )
            crop_predictions.append(next_latent)
            if self.soil_transition is not None:
                if not self.freeze_soil_rollout:
                    current_soil = self.soil_transition(
                        current_soil,
                        next_latent,
                        actions[:, step],
                        action_masks[:, step],
                    )
                soil_predictions.append(current_soil)
            appended = next_latent
            if teacher_latents is not None and teacher_forcing > 0:
                choose_teacher = (
                    torch.rand(next_latent.shape[0], 1, device=next_latent.device)
                    < teacher_forcing
                )
                appended = torch.where(choose_teacher, teacher_latents[:, step], next_latent)
            history = torch.cat([history[:, 1:], appended.unsqueeze(1)], dim=1)
        crop_stack = torch.stack(crop_predictions, dim=1)
        if return_soil:
            if not soil_predictions:
                raise ValueError("return_soil=True requires model.dynamic_soil=true")
            return crop_stack, torch.stack(soil_predictions, dim=1)
        return crop_stack

    def decode_soil(self, soil_latents: torch.Tensor) -> torch.Tensor:
        batch, horizon, width = soil_latents.shape
        decoded = self.soil_autoencoder.decode(
            soil_latents.reshape(batch * horizon, width), 1
        ).squeeze(1)
        return decoded.reshape(batch, horizon, -1)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        crop_args = [
            batch["dssat_history"],
            batch["dssat_history_mask"],
            batch["wofost_history"],
            batch["wofost_history_mask"],
        ]
        if self.aquacrop_encoder is not None:
            crop_args.extend([batch["aquacrop_history"], batch["aquacrop_history_mask"]])
        encoded = self.encode_crop(*crop_args, return_weights=True)
        history, fusion_weights = encoded[0], encoded[-1]
        soil_latent = self.soil_autoencoder.encode(
            batch["soil_history"], batch["soil_history_mask"]
        )
        if self.soil_transition is not None:
            latent, soil_latents = self.rollout(
                history,
                soil_latent,
                batch["action_future"],
                batch["action_future_mask"],
                return_soil=True,
            )
        else:
            latent = self.rollout(
                history,
                soil_latent,
                batch["action_future"],
                batch["action_future_mask"],
            )
            soil_latents = None
        histories = {domain: batch[f"{domain}_history"] for domain in self.crop_domains}
        history_masks = {
            domain: batch[f"{domain}_history_mask"] for domain in self.crop_domains
        }
        decoded = self.decode_forecast(
            latent, histories, history_masks, soil_latents=soil_latents
        )
        output = {
            "latent": latent,
            "joint": decoded[0],
            "fusion_weights": fusion_weights,
            **dict(zip(self.crop_domains, decoded[1:])),
        }
        if soil_latents is not None:
            output["soil_latent"] = soil_latents
            output["soil"] = self.decode_soil(soil_latents)
        return output


def build_model(schema: dict[str, list[str]], cfg: dict) -> CropFusionModel:
    dimensions = {key: len(value) for key, value in schema.items()}
    return CropFusionModel(dimensions, cfg["model"], schema=schema)
