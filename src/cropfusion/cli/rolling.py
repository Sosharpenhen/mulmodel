from __future__ import annotations

import argparse
import json
from pathlib import Path

from cropfusion.data.normalization import FeatureNormalizer
from cropfusion.rolling import (
    evaluate_rolling_forecasts,
    resolve_indicators,
    rolling_forecast_npz,
    save_rolling_plots,
    select_sequence,
    sequence_catalog,
)
from cropfusion.training import load_checkpoint, resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Run rolling-origin forecast evaluation")
    parser.add_argument("--checkpoint", required=True)
    sequence_group = parser.add_mutually_exclusive_group()
    sequence_group.add_argument("--sequence", help="Path to one prepared .npz sequence")
    sequence_group.add_argument("--sequence-id", help="Sequence ID from the selected split")
    parser.add_argument(
        "--sequence-index", type=int, default=0,
        help="Zero-based sequence position in the selected split (default: 0)",
    )
    parser.add_argument(
        "--split", choices=["train", "val", "test"], default="test",
        help="Split used by automatic sequence selection (default: test)",
    )
    parser.add_argument(
        "--processed-dir",
        help="Override checkpoint data.processed_dir if prepared data was moved",
    )
    parser.add_argument(
        "--list-sequences", action="store_true",
        help="List sequences in --split and exit",
    )
    parser.add_argument(
        "--list-limit", type=int, default=50,
        help="Maximum rows shown by --list-sequences; 0 lists all",
    )
    parser.add_argument("--start-date", default=None, help="First forecast start (YYYY-MM-DD)")
    parser.add_argument("--end-date", default=None, help="Last forecast start (YYYY-MM-DD)")
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--stride", type=int, default=1, help="Days between forecast starts")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--indicators", nargs="*", default=None,
        help=(
            "Indicators to plot, e.g. DSSAT:LAID WOFOST:LAI "
            "AQUACROP:biomass (comma-separated also accepted)"
        ),
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    device = resolve_device("auto")
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    cfg = checkpoint["config"]
    schema = checkpoint["schema"]
    if args.list_sequences:
        root, records = sequence_catalog(cfg, args.split, args.processed_dir)
        limit = len(records) if args.list_limit == 0 else min(args.list_limit, len(records))
        print(f"Processed directory: {root}")
        print(f"{args.split} sequences: {len(records)}")
        print("INDEX\tYEAR\tSTART\tEND\tSEQUENCE_ID")
        for index, record in enumerate(records[:limit]):
            print(
                f"{index}\t{record.get('year', '')}\t{record.get('start_date', '')}\t"
                f"{record.get('end_date', '')}\t{record['sequence_id']}"
            )
        if limit < len(records):
            print(f"... {len(records) - limit} more; use --list-limit 0 to show all")
        return

    record = None
    if args.sequence:
        sequence_path = Path(args.sequence).expanduser()
        if not sequence_path.exists():
            raise FileNotFoundError(f"Prepared sequence not found: {sequence_path}")
    else:
        sequence_path, record = select_sequence(
            cfg,
            split=args.split,
            sequence_id=args.sequence_id,
            sequence_index=args.sequence_index,
            processed_dir=args.processed_dir,
        )
    output_dir = Path(
        args.output_dir or checkpoint_path.parent / "rolling" / sequence_path.stem
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    normalizer = FeatureNormalizer.load(checkpoint_path.parent / "normalizer.json")
    selected = resolve_indicators(args.indicators, schema)
    frame = rolling_forecast_npz(
        model=model,
        npz_path=sequence_path,
        normalizer=normalizer,
        schema=schema,
        history=cfg["data"]["history_length"],
        horizon=(
            args.horizon
            if args.horizon is not None
            else cfg["data"]["forecast_horizon"]
        ),
        device=device,
        start_date=args.start_date,
        end_date=args.end_date,
        stride=args.stride,
        batch_size=args.batch_size,
    )
    predictions_path = output_dir / "rolling_predictions.csv"
    metrics_path = output_dir / "rolling_metrics.json"
    frame.to_csv(predictions_path, index=False)
    metrics_path.write_text(
        json.dumps(evaluate_rolling_forecasts(frame), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    plot_paths = [] if args.no_plots else save_rolling_plots(frame, selected, output_dir / "plots")
    print(f"Sequence: {record['sequence_id'] if record else sequence_path.stem}")
    print(f"Sequence file: {sequence_path}")
    print(f"Predictions: {predictions_path}")
    print(f"Metrics: {metrics_path}")
    print("Selected indicators: " + ", ".join(f"{d.upper()}:{n}" for d, n in selected))
    if plot_paths:
        print(f"Plots: {output_dir / 'plots'} ({len(plot_paths)} files)")


if __name__ == "__main__":
    main()
