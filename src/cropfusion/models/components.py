from __future__ import annotations

import torch
from torch import nn


def make_mlp(in_dim: int, hidden_dim: int, out_dim: int, layers: int, dropout: float):
    modules: list[nn.Module] = []
    current = in_dim
    for _ in range(max(layers - 1, 0)):
        modules.extend(
            [nn.Linear(current, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout)]
        )
        current = hidden_dim
    modules.append(nn.Linear(current, out_dim))
    return nn.Sequential(*modules)


class MaskedFeatureEncoder(nn.Module):
    """Encodes a state vector while keeping missingness distinct from a numeric zero."""

    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int, layers: int, dropout: float):
        super().__init__()
        self.net = make_mlp(input_dim * 2, hidden_dim, latent_dim, layers, dropout)

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        clean = torch.where(mask.bool(), values, torch.zeros_like(values))
        return self.net(torch.cat([clean, mask.to(values.dtype)], dim=-1))


class SharedPrivateFeatureEncoder(nn.Module):
    """Separate simulator-invariant state from domain-specific residual state."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        shared_dim: int,
        private_dim: int,
        layers: int,
        dropout: float,
    ):
        super().__init__()
        self.shared = MaskedFeatureEncoder(input_dim, hidden_dim, shared_dim, layers, dropout)
        self.private = MaskedFeatureEncoder(input_dim, hidden_dim, private_dim, layers, dropout)

    def forward(
        self, values: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.shared(values, mask), self.private(values, mask)


class JointCropDecoder(nn.Module):
    def __init__(
        self, latent_dim: int, hidden_dim: int, dssat_dim: int, wofost_dim: int,
        layers: int, dropout: float, aquacrop_dim: int = 0,
    ):
        super().__init__()
        self.dssat_dim = dssat_dim
        self.wofost_dim = wofost_dim
        self.aquacrop_dim = aquacrop_dim
        # These are the two cross-domain decoders. The joint decoder is their
        # direct concatenation, matching the requested output definition.
        self.dssat_decoder = make_mlp(latent_dim, hidden_dim, dssat_dim, layers, dropout)
        self.wofost_decoder = make_mlp(latent_dim, hidden_dim, wofost_dim, layers, dropout)
        self.aquacrop_decoder = (
            make_mlp(latent_dim, hidden_dim, aquacrop_dim, layers, dropout)
            if aquacrop_dim else None
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        outputs = [self.dssat_decoder(latent), self.wofost_decoder(latent)]
        if self.aquacrop_decoder is not None:
            outputs.append(self.aquacrop_decoder(latent))
        return torch.cat(outputs, dim=-1)

    def split(self, prediction: torch.Tensor) -> tuple[torch.Tensor, ...]:
        d_end = self.dssat_dim
        w_end = d_end + self.wofost_dim
        outputs = [prediction[..., :d_end], prediction[..., d_end:w_end]]
        if self.aquacrop_dim:
            outputs.append(prediction[..., w_end : w_end + self.aquacrop_dim])
        return tuple(outputs)


class SoilSequenceAutoencoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, latent_dim: int, layers: int, dropout: float):
        super().__init__()
        gru_dropout = dropout if layers > 1 else 0.0
        self.encoder = nn.GRU(
            input_dim * 2,
            hidden_dim,
            num_layers=layers,
            batch_first=True,
            dropout=gru_dropout,
        )
        self.to_latent = nn.Linear(hidden_dim, latent_dim)
        self.from_latent = nn.Linear(latent_dim, hidden_dim * layers)
        self.decoder = nn.GRU(
            latent_dim,
            hidden_dim,
            num_layers=layers,
            batch_first=True,
            dropout=gru_dropout,
        )
        self.output = nn.Linear(hidden_dim, input_dim)
        self.layers = layers
        self.hidden_dim = hidden_dim

    def encode(self, values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        clean = torch.where(mask.bool(), values, torch.zeros_like(values))
        _, hidden = self.encoder(torch.cat([clean, mask.to(values.dtype)], dim=-1))
        return self.to_latent(hidden[-1])

    def decode(self, latent: torch.Tensor, length: int) -> torch.Tensor:
        hidden = self.from_latent(latent).view(latent.shape[0], self.layers, self.hidden_dim)
        hidden = hidden.transpose(0, 1).contiguous()
        repeated = latent.unsqueeze(1).expand(-1, length, -1)
        decoded, _ = self.decoder(repeated, hidden)
        return self.output(decoded)

    def forward(self, values: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        latent = self.encode(values, mask)
        return latent, self.decode(latent, values.shape[1])


class LatentTransition(nn.Module):
    def __init__(
        self,
        latent_dim: int,
        action_dim: int,
        soil_latent_dim: int,
        hidden_dim: int,
        layers: int,
        dropout: float,
    ):
        super().__init__()
        self.history = nn.GRU(
            latent_dim,
            hidden_dim,
            num_layers=layers,
            batch_first=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.context = make_mlp(action_dim * 2 + soil_latent_dim, hidden_dim, hidden_dim, 2, dropout)
        self.delta = make_mlp(hidden_dim * 2 + latent_dim, hidden_dim, latent_dim, 3, dropout)

    def forward(
        self,
        latent_history: torch.Tensor,
        action: torch.Tensor,
        action_mask: torch.Tensor,
        soil_latent: torch.Tensor,
    ) -> torch.Tensor:
        _, hidden = self.history(latent_history)
        clean_action = torch.where(action_mask.bool(), action, torch.zeros_like(action))
        context = self.context(torch.cat([clean_action, action_mask.to(action.dtype), soil_latent], dim=-1))
        last = latent_history[:, -1]
        delta = self.delta(torch.cat([hidden[-1], context, last], dim=-1))
        return last + delta


class SoilLatentTransition(nn.Module):
    """Advance soil/water state jointly with weather, management and crop state."""

    def __init__(
        self,
        soil_latent_dim: int,
        crop_latent_dim: int,
        action_dim: int,
        hidden_dim: int,
        dropout: float,
    ):
        super().__init__()
        self.delta = make_mlp(
            soil_latent_dim + crop_latent_dim + action_dim * 2,
            hidden_dim,
            soil_latent_dim,
            3,
            dropout,
        )

    def forward(
        self,
        soil_latent: torch.Tensor,
        crop_latent: torch.Tensor,
        action: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> torch.Tensor:
        clean_action = torch.where(action_mask.bool(), action, torch.zeros_like(action))
        delta = self.delta(
            torch.cat(
                [soil_latent, crop_latent, clean_action, action_mask.to(action.dtype)],
                dim=-1,
            )
        )
        return soil_latent + delta
