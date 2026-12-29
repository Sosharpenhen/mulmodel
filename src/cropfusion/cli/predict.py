from __future__ import annotations

import argparse
from pathlib import Path

from cropfusion.data.normalization import FeatureNormalizer
from cropfusion.prediction import predict_npz
from cropfusion.training import load_checkpoint, resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Autoregressively predict one prepared sequence")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--sequence", required=True, help="Path to a prepared .npz sequence")
    parser.add_argument("--start-date", default=None, help="First predicted day (YYYY-MM-DD)")
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--output", default="prediction.csv")
    args = parser.parse_args()
    checkpoint_path = Path(args.checkpoint)
    device = resolve_device("auto")
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    cfg = checkpoint["config"]
    configured_horizon = int(cfg["data"]["forecast_horizon"])
    if (
        checkpoint.get("model_family") == "baseline"
        and args.horizon is not None
        and args.horizon != configured_horizon
    ):
        raise ValueError(
            "Direct comparison models use the training forecast horizon; "
            f"expected --horizon {configured_horizon}, got {args.horizon}"
        )
    normalizer = FeatureNormalizer.load(checkpoint_path.parent / "normalizer.json")
    frame = predict_npz(
        model,
        args.sequence,
        normalizer,
        checkpoint["schema"],
        cfg["data"]["history_length"],
        args.horizon or configured_horizon,
        device,
        args.start_date,
    )
    frame.to_csv(args.output, index=False)
    print(f"Prediction: {args.output}")


if __name__ == "__main__":
    main()
