"""Run one matched TriMCS ablation using the established protocol driver."""
from __future__ import annotations

from experiments.y2016_2025_protocol_v1 import run_experiment_v2 as protocol


def apply_variant(cfg: dict, variant: str) -> None:
    if variant == "full" or variant == "no_aquacrop":
        return
    if variant == "no_mechanistic":
        cfg["training"]["loss_weights"]["mechanistic"] = 0.0
    elif variant == "static_soil":
        # Keep the soil encoder, transition module and WOFOST head shape fixed.
        # Only stop the forecast-time soil update.
        cfg["model"]["freeze_soil_rollout"] = True
    elif variant == "no_private_context":
        cfg["model"]["private_forecast_context"] = False
    elif variant == "equal_fusion":
        cfg["model"]["learned_fusion"] = False
    else:
        raise ValueError(f"Unknown strict ablation: {variant}")


protocol.apply_variant = apply_variant

if __name__ == "__main__":
    protocol.main()
