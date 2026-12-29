from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from cropfusion.losses import masked_mse
from cropfusion.models.components import make_mlp


def _masked_values(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return torch.where(mask.bool(), values, torch.zeros_like(values))


def _history_input(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    channels = []
    for name in ("dssat", "wofost", "aquacrop", "soil"):
        if f"{name}_history" not in batch:
            continue
        values = batch[f"{name}_history"]
        mask = batch[f"{name}_history_mask"]
        channels.extend((_masked_values(values, mask), mask.to(values.dtype)))
    return torch.cat(channels, dim=-1)


def _domain_history_input(batch: dict[str, torch.Tensor], domain: str) -> torch.Tensor:
    values = batch[f"{domain}_history"]
    mask = batch[f"{domain}_history_mask"]
    return torch.cat((_masked_values(values, mask), mask.to(values.dtype)), dim=-1)


def _future_actions(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    values = batch["action_future"]
    mask = batch["action_future_mask"]
    return torch.cat((_masked_values(values, mask), mask.to(values.dtype)), dim=-1)


class ForecastBaseline(nn.Module):
    """Common output contract used by the existing evaluator and predictor."""

    def __init__(self, dssat_dim: int, wofost_dim: int, aquacrop_dim: int = 0):
        super().__init__()
        self.dssat_dim = dssat_dim
        self.wofost_dim = wofost_dim
        self.aquacrop_dim = aquacrop_dim
        self.domain_dims = {"dssat": dssat_dim, "wofost": wofost_dim}
        if aquacrop_dim:
            self.domain_dims["aquacrop"] = aquacrop_dim
        self.output_dim = sum(self.domain_dims.values())

    def _outputs(self, joint: torch.Tensor) -> dict[str, torch.Tensor]:
        outputs = {"joint": joint}
        offset = 0
        for domain, size in self.domain_dims.items():
            outputs[domain] = joint[..., offset : offset + size]
            offset += size
        return outputs

    def training_loss(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, float]]:
        output = self(batch)
        losses = {
            domain: masked_mse(
                output[domain], batch[f"{domain}_future"], batch[f"{domain}_future_mask"]
            )
            for domain in self.domain_dims
        }
        loss = sum(losses.values())
        return loss, {domain: value.item() for domain, value in losses.items()}


class PersistenceBaseline(ForecastBaseline):
    """Repeat the latest observed value of every target through the horizon."""

    def __init__(
        self,
        dssat_dim: int,
        wofost_dim: int,
        aquacrop_dim: int,
        horizon: int,
    ):
        super().__init__(dssat_dim, wofost_dim, aquacrop_dim)
        self.horizon = horizon

    @staticmethod
    def _last_observed(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        last = torch.zeros_like(values[:, 0])
        found = torch.zeros_like(mask[:, 0], dtype=torch.bool)
        for step in range(values.shape[1] - 1, -1, -1):
            valid = mask[:, step].bool() & ~found
            last = torch.where(valid, values[:, step], last)
            found |= mask[:, step].bool()
        return last

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        outputs = {}
        pieces = []
        for domain in self.domain_dims:
            latest = self._last_observed(
                batch[f"{domain}_history"], batch[f"{domain}_history_mask"]
            )
            forecast = latest.unsqueeze(1).expand(-1, self.horizon, -1)
            outputs[domain] = forecast
            pieces.append(forecast)
        outputs["joint"] = torch.cat(pieces, dim=-1)
        return outputs


class PatchTSTBaseline(ForecastBaseline):
    """Channel-independent patch Transformer with an exogenous-action head.

    Values and observation masks are separate input channels. Each channel is
    patched and encoded by the same Transformer, following PatchTST's central
    channel-independent design. A joint head mixes the encoded channels with
    known future weather/management actions to predict both crop-model domains.
    """

    def __init__(
        self,
        input_dim: int,
        action_dim: int,
        dssat_dim: int,
        wofost_dim: int,
        aquacrop_dim: int,
        history_length: int,
        horizon: int,
        cfg: dict[str, Any],
    ):
        super().__init__(dssat_dim, wofost_dim, aquacrop_dim)
        self.history_length = history_length
        self.horizon = horizon
        self.patch_length = min(int(cfg.get("patch_length", 7)), history_length)
        self.patch_stride = int(cfg.get("patch_stride", 4))
        if self.patch_length < 1:
            raise ValueError("PatchTST patch_length must be positive")
        if self.patch_stride < 1:
            raise ValueError("PatchTST patch_stride must be positive")
        d_model = int(cfg.get("d_model", 64))
        heads = int(cfg.get("heads", 4))
        layers = int(cfg.get("layers", 3))
        dropout = float(cfg.get("dropout", 0.1))
        if d_model % heads:
            raise ValueError("PatchTST d_model must be divisible by heads")
        self.patch_embedding = nn.Linear(self.patch_length, d_model)
        max_patches = 1 + math.ceil(max(history_length - self.patch_length, 0) / self.patch_stride)
        self.position = nn.Parameter(torch.zeros(1, 1, max_patches, d_model))
        nn.init.trunc_normal_(self.position, std=0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=heads,
            dim_feedforward=int(cfg.get("ff_dim", d_model * 4)),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        action_hidden = int(cfg.get("action_hidden_dim", 64))
        self.action_encoder = make_mlp(
            horizon * action_dim, action_hidden, action_hidden, 2, dropout
        )
        head_hidden = int(cfg.get("head_hidden_dim", 256))
        self.head = make_mlp(
            input_dim * d_model + action_hidden,
            head_hidden,
            horizon * self.output_dim,
            2,
            dropout,
        )

    def _patches(self, x: torch.Tensor) -> torch.Tensor:
        # [B, L, C] -> [B, C, N, patch_length], replicating the latest value.
        x = x.transpose(1, 2)
        length = x.shape[-1]
        needed = max(self.patch_length - length, 0)
        if length + needed > self.patch_length:
            remainder = (length + needed - self.patch_length) % self.patch_stride
            needed += (self.patch_stride - remainder) % self.patch_stride
        if needed:
            x = F.pad(x, (0, needed), mode="replicate")
        return x.unfold(-1, self.patch_length, self.patch_stride)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        x = _history_input(batch)
        patches = self._patches(x)
        batch_size, channels, patch_count, _ = patches.shape
        tokens = self.patch_embedding(patches) + self.position[:, :, :patch_count]
        tokens = tokens.reshape(batch_size * channels, patch_count, -1)
        encoded = self.encoder(tokens).mean(dim=1).reshape(batch_size, channels, -1)
        action = self.action_encoder(_future_actions(batch).flatten(1))
        joint = self.head(torch.cat((encoded.flatten(1), action), dim=-1))
        return self._outputs(joint.view(batch_size, self.horizon, self.output_dim))


class DLinearBaseline(ForecastBaseline):
    """Decomposition-Linear time-series baseline with known future actions."""

    def __init__(
        self,
        input_dim: int,
        action_dim: int,
        dssat_dim: int,
        wofost_dim: int,
        aquacrop_dim: int,
        history_length: int,
        horizon: int,
        cfg: dict[str, Any],
    ):
        super().__init__(dssat_dim, wofost_dim, aquacrop_dim)
        self.horizon = horizon
        kernel = int(cfg.get("moving_average", 5))
        if kernel < 1 or kernel % 2 == 0:
            raise ValueError("DLinear moving_average must be a positive odd integer")
        self.moving_average = kernel
        self.seasonal = nn.Linear(history_length, horizon)
        self.trend = nn.Linear(history_length, horizon)
        hidden = int(cfg.get("hidden_dim", 256))
        dropout = float(cfg.get("dropout", 0.1))
        self.output_head = make_mlp(
            input_dim * horizon + action_dim * horizon,
            hidden,
            self.output_dim * horizon,
            2,
            dropout,
        )

    def _decompose(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        transposed = x.transpose(1, 2)
        pad = self.moving_average // 2
        padded = F.pad(transposed, (pad, pad), mode="replicate")
        trend = F.avg_pool1d(padded, kernel_size=self.moving_average, stride=1)
        return transposed - trend, trend

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        seasonal, trend = self._decompose(_history_input(batch))
        temporal = self.seasonal(seasonal) + self.trend(trend)
        features = torch.cat((temporal.flatten(1), _future_actions(batch).flatten(1)), dim=-1)
        joint = self.output_head(features)
        return self._outputs(joint.view(joint.shape[0], self.horizon, self.output_dim))


class EarlyFusionGRUBaseline(ForecastBaseline):
    """Early-fusion recurrent baseline with known future exogenous inputs.

    All simulator states, soil/water states, and their observation masks are
    concatenated before a GRU encoder. A small recurrent decoder receives the
    same future weather/management inputs as CropFusion and directly predicts
    the joint DSSAT/WOFOST/AquaCrop state. It intentionally has no domain-
    specific encoders, latent alignment, reliability gating, or mechanistic
    penalties, making it a clean test of whether those additions help beyond a
    conventional recurrent backbone.
    """

    def __init__(
        self,
        input_dim: int,
        action_dim: int,
        dssat_dim: int,
        wofost_dim: int,
        aquacrop_dim: int,
        horizon: int,
        cfg: dict[str, Any],
    ):
        super().__init__(dssat_dim, wofost_dim, aquacrop_dim)
        self.horizon = horizon
        hidden = int(cfg.get("hidden_dim", 256))
        layers = int(cfg.get("layers", 2))
        dropout = float(cfg.get("dropout", 0.1))
        if layers < 1:
            raise ValueError("GRU layers must be positive")
        self.encoder = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden,
            num_layers=layers,
            dropout=dropout if layers > 1 else 0.0,
            batch_first=True,
        )
        self.decoder_cell = nn.GRUCell(action_dim, hidden)
        self.state_norm = nn.LayerNorm(hidden)
        self.output_head = make_mlp(
            hidden,
            int(cfg.get("head_hidden_dim", hidden)),
            self.output_dim,
            2,
            dropout,
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        _, hidden = self.encoder(_history_input(batch))
        state = hidden[-1]
        predictions = []
        for action in _future_actions(batch).unbind(dim=1):
            state = self.decoder_cell(action, state)
            predictions.append(self.output_head(self.state_norm(state)))
        return self._outputs(torch.stack(predictions, dim=1))


class MultiModelFusionGRUBaseline(ForecastBaseline):
    """Late-fusion GRU baseline for comparing simulator-combination rules.

    Each crop simulator is encoded independently with an identically sized GRU.
    The resulting simulator states are combined by one of three deliberately
    simple rules: an equal-weight mean, global learned softmax weights, or
    sample-dependent softmax gates. Soil/water history is encoded separately
    and only conditions the common forecast decoder, so it cannot dominate the
    comparison between crop-simulator fusion rules.
    """

    def __init__(
        self,
        action_dim: int,
        dssat_dim: int,
        wofost_dim: int,
        aquacrop_dim: int,
        soil_dim: int,
        horizon: int,
        fusion: str,
        cfg: dict[str, Any],
    ):
        super().__init__(dssat_dim, wofost_dim, aquacrop_dim)
        if fusion not in {"mean", "static", "gated"}:
            raise ValueError(f"Unsupported multi-model fusion rule: {fusion}")
        self.fusion = fusion
        self.horizon = horizon
        hidden = int(cfg.get("hidden_dim", 192))
        layers = int(cfg.get("layers", 1))
        dropout = float(cfg.get("dropout", 0.1))
        if layers < 1:
            raise ValueError("Fusion GRU layers must be positive")
        recurrent_dropout = dropout if layers > 1 else 0.0
        self.domain_encoders = nn.ModuleDict(
            {
                domain: nn.GRU(
                    input_size=2 * size,
                    hidden_size=hidden,
                    num_layers=layers,
                    dropout=recurrent_dropout,
                    batch_first=True,
                )
                for domain, size in self.domain_dims.items()
            }
        )
        self.soil_encoder = nn.GRU(
            input_size=2 * soil_dim,
            hidden_size=hidden,
            num_layers=layers,
            dropout=recurrent_dropout,
            batch_first=True,
        )
        domain_count = len(self.domain_dims)
        if fusion == "static":
            self.fusion_logits = nn.Parameter(torch.zeros(domain_count))
        elif fusion == "gated":
            gate_hidden = int(cfg.get("gate_hidden_dim", hidden))
            self.gate = make_mlp(
                hidden * (domain_count + 1),
                gate_hidden,
                domain_count,
                2,
                dropout,
            )
        self.initial_state = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
        )
        self.decoder_cell = nn.GRUCell(action_dim, hidden)
        self.state_norm = nn.LayerNorm(hidden)
        self.output_head = make_mlp(
            hidden,
            int(cfg.get("head_hidden_dim", hidden)),
            self.output_dim,
            2,
            dropout,
        )

    def _encoded_states(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        simulator_states = []
        for domain, encoder in self.domain_encoders.items():
            _, hidden = encoder(_domain_history_input(batch, domain))
            simulator_states.append(hidden[-1])
        _, soil_hidden = self.soil_encoder(_domain_history_input(batch, "soil"))
        return simulator_states, soil_hidden[-1]

    def fusion_weights(
        self,
        simulator_states: list[torch.Tensor],
        soil_state: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = soil_state.shape[0]
        domain_count = len(simulator_states)
        if self.fusion == "mean":
            return soil_state.new_full((batch_size, domain_count), 1.0 / domain_count)
        if self.fusion == "static":
            return torch.softmax(self.fusion_logits, dim=0).unsqueeze(0).expand(batch_size, -1)
        gate_input = torch.cat((*simulator_states, soil_state), dim=-1)
        return torch.softmax(self.gate(gate_input), dim=-1)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        simulator_states, soil_state = self._encoded_states(batch)
        weights = self.fusion_weights(simulator_states, soil_state)
        stacked = torch.stack(simulator_states, dim=1)
        fused = (stacked * weights.unsqueeze(-1)).sum(dim=1)
        state = self.initial_state(torch.cat((fused, soil_state), dim=-1))
        predictions = []
        for action in _future_actions(batch).unbind(dim=1):
            state = self.decoder_cell(action, state)
            predictions.append(self.output_head(self.state_norm(state)))
        return self._outputs(torch.stack(predictions, dim=1))


class RSSMWorldModel(ForecastBaseline):
    """A recurrent stochastic state-space world model (Dreamer-style RSSM).

    The posterior consumes observed crop targets only during training. Inference
    rolls the learned prior forward using future weather and management actions,
    so evaluation never leaks future DSSAT/WOFOST/AquaCrop states.
    """

    def __init__(
        self,
        history_input_dim: int,
        action_dim: int,
        dssat_dim: int,
        wofost_dim: int,
        aquacrop_dim: int,
        horizon: int,
        cfg: dict[str, Any],
    ):
        super().__init__(dssat_dim, wofost_dim, aquacrop_dim)
        self.horizon = horizon
        self.deter_dim = int(cfg.get("deterministic_dim", 128))
        self.stoch_dim = int(cfg.get("stochastic_dim", 32))
        embed_dim = int(cfg.get("embedding_dim", 128))
        hidden = int(cfg.get("hidden_dim", 256))
        dropout = float(cfg.get("dropout", 0.1))
        self.kl_weight = float(cfg.get("kl_weight", 0.1))
        self.free_nats = float(cfg.get("free_nats", 1.0))
        self.history_encoder = make_mlp(history_input_dim, hidden, embed_dim, 2, dropout)
        self.target_encoder = make_mlp(self.output_dim * 2, hidden, embed_dim, 2, dropout)
        self.history_cell = nn.GRUCell(embed_dim + self.stoch_dim, self.deter_dim)
        self.transition_cell = nn.GRUCell(action_dim + self.stoch_dim, self.deter_dim)
        self.prior = make_mlp(self.deter_dim, hidden, self.stoch_dim * 2, 2, dropout)
        self.posterior = make_mlp(
            self.deter_dim + embed_dim, hidden, self.stoch_dim * 2, 2, dropout
        )
        self.decoder = make_mlp(
            self.deter_dim + self.stoch_dim, hidden, self.output_dim, 3, dropout
        )

    @staticmethod
    def _distribution(parameters: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, raw_std = parameters.chunk(2, dim=-1)
        std = F.softplus(raw_std) + 0.1
        return mean, std

    @staticmethod
    def _sample(mean: torch.Tensor, std: torch.Tensor, sample: bool) -> torch.Tensor:
        return mean + std * torch.randn_like(std) if sample else mean

    @staticmethod
    def _kl(
        q_mean: torch.Tensor,
        q_std: torch.Tensor,
        p_mean: torch.Tensor,
        p_std: torch.Tensor,
    ) -> torch.Tensor:
        variance_ratio = (q_std.square() + (q_mean - p_mean).square()) / p_std.square()
        return (torch.log(p_std / q_std) + 0.5 * variance_ratio - 0.5).sum(dim=-1)

    def _observe_history(
        self, batch: dict[str, torch.Tensor], sample: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        encoded = self.history_encoder(_history_input(batch))
        deter = encoded.new_zeros(encoded.shape[0], self.deter_dim)
        stoch = encoded.new_zeros(encoded.shape[0], self.stoch_dim)
        for step in range(encoded.shape[1]):
            deter = self.history_cell(torch.cat((encoded[:, step], stoch), dim=-1), deter)
            mean, std = self._distribution(self.posterior(torch.cat((deter, encoded[:, step]), -1)))
            stoch = self._sample(mean, std, sample)
        return deter, stoch

    def _target_input(self, batch: dict[str, torch.Tensor], step: int) -> torch.Tensor:
        values = torch.cat(
            tuple(batch[f"{domain}_future"][:, step] for domain in self.domain_dims), dim=-1
        )
        masks = torch.cat(
            tuple(batch[f"{domain}_future_mask"][:, step] for domain in self.domain_dims), dim=-1
        )
        return torch.cat((_masked_values(values, masks), masks.to(values.dtype)), dim=-1)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        deter, stoch = self._observe_history(batch, sample=False)
        actions = _future_actions(batch)
        predictions = []
        for step in range(actions.shape[1]):
            deter = self.transition_cell(torch.cat((actions[:, step], stoch), dim=-1), deter)
            mean, _ = self._distribution(self.prior(deter))
            stoch = mean
            predictions.append(self.decoder(torch.cat((deter, stoch), dim=-1)))
        return self._outputs(torch.stack(predictions, dim=1))

    def training_loss(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, dict[str, float]]:
        deter, stoch = self._observe_history(batch, sample=self.training)
        actions = _future_actions(batch)
        predictions = []
        kl_terms = []
        for step in range(actions.shape[1]):
            deter = self.transition_cell(torch.cat((actions[:, step], stoch), dim=-1), deter)
            p_mean, p_std = self._distribution(self.prior(deter))
            target_embed = self.target_encoder(self._target_input(batch, step))
            q_mean, q_std = self._distribution(
                self.posterior(torch.cat((deter, target_embed), dim=-1))
            )
            stoch = self._sample(q_mean, q_std, self.training)
            predictions.append(self.decoder(torch.cat((deter, stoch), dim=-1)))
            kl_terms.append(self._kl(q_mean, q_std, p_mean, p_std))
        output = self._outputs(torch.stack(predictions, dim=1))
        output_losses = {
            domain: masked_mse(
                output[domain], batch[f"{domain}_future"], batch[f"{domain}_future_mask"]
            )
            for domain in self.domain_dims
        }
        kl = torch.stack(kl_terms, dim=1).mean()
        kl_objective = torch.clamp(kl, min=self.free_nats)
        loss = sum(output_losses.values()) + self.kl_weight * kl_objective
        return loss, {
            **{domain: value.item() for domain, value in output_losses.items()},
            "kl": kl.item(),
        }


def build_baseline(
    schema: dict[str, list[str]], data_cfg: dict[str, Any], baseline_cfg: dict[str, Any]
) -> ForecastBaseline:
    name = str(baseline_cfg["name"]).lower()
    model_cfg = baseline_cfg.get("model", {})
    dssat_dim = len(schema["dssat"])
    wofost_dim = len(schema["wofost"])
    aquacrop_dim = len(schema.get("aquacrop", []))
    history_input_dim = 2 * (
        dssat_dim + wofost_dim + aquacrop_dim + len(schema["soil"])
    )
    action_input_dim = 2 * len(schema["action"])
    common = dict(
        action_dim=action_input_dim,
        dssat_dim=dssat_dim,
        wofost_dim=wofost_dim,
        aquacrop_dim=aquacrop_dim,
        horizon=int(data_cfg["forecast_horizon"]),
        cfg=model_cfg,
    )
    if name == "persistence":
        return PersistenceBaseline(
            dssat_dim=dssat_dim,
            wofost_dim=wofost_dim,
            aquacrop_dim=aquacrop_dim,
            horizon=int(data_cfg["forecast_horizon"]),
        )
    if name == "patchtst":
        return PatchTSTBaseline(
            input_dim=history_input_dim,
            history_length=int(data_cfg["history_length"]),
            **common,
        )
    if name == "dlinear":
        return DLinearBaseline(
            input_dim=history_input_dim,
            history_length=int(data_cfg["history_length"]),
            **common,
        )
    if name == "gru":
        return EarlyFusionGRUBaseline(input_dim=history_input_dim, **common)
    fusion_rules = {
        "mean_fusion": "mean",
        "static_fusion": "static",
        "gated_fusion": "gated",
    }
    if name in fusion_rules:
        return MultiModelFusionGRUBaseline(
            soil_dim=len(schema["soil"]),
            fusion=fusion_rules[name],
            **common,
        )
    if name == "rssm":
        return RSSMWorldModel(history_input_dim=history_input_dim, **common)
    raise ValueError(f"Unknown baseline model: {name}")
