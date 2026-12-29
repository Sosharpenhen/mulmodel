from __future__ import annotations

import argparse
import json
from pathlib import Path

from cropfusion.data.dataset import create_dataloaders, create_evaluation_dataloader
from cropfusion.evaluation import evaluate_model, save_evaluation_plots, save_metrics
from cropfusion.training import load_checkpoint, resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an autoregressive checkpoint")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument(
        "--processed-dir",
        default=None,
        help=(
            "External held-out processed dataset containing index.json. When set, "
            "--split is ignored and every selected record is evaluated."
        ),
    )
    parser.add_argument("--year", type=int, default=None, help="Filter external data by year")
    parser.add_argument(
        "--max-sequences",
        type=int,
        default=None,
        help="Use the first N external sequences in index order",
    )
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--plot-dir",
        default=None,
        help="Directory for PNG plots (default: <checkpoint-dir>/plots_<split>)",
    )
    parser.add_argument("--no-plots", action="store_true", help="Only write the metrics JSON")
    args = parser.parse_args()
    checkpoint_path = Path(args.checkpoint)
    device = resolve_device("auto")
    model, checkpoint = load_checkpoint(checkpoint_path, device)
    cfg = checkpoint["config"]
    normalizer_path = checkpoint_path.parent / "normalizer.json"
    selection = None
    if args.processed_dir:
        loader, normalizer, schema, selection = create_evaluation_dataloader(
            cfg,
            args.processed_dir,
            normalizer_path,
            year=args.year,
            max_sequences=args.max_sequences,
            show_progress=True,
        )
        evaluation_name = f"held-out-{args.year or 'all'}"
    else:
        if args.year is not None or args.max_sequences is not None:
            parser.error("--year and --max-sequences require --processed-dir")
        loaders, normalizer, schema = create_dataloaders(
            cfg,
            normalizer_path,
            show_progress=True,
        )
        loader = loaders[args.split]
        evaluation_name = args.split
    if schema != checkpoint["schema"]:
        raise ValueError(
            "Evaluation schema does not match the checkpoint schema. "
            "Prepare the held-out year with the same feature lists used for training."
        )
    metrics = evaluate_model(
        model,
        loader,
        normalizer,
        schema,
        device,
        progress_desc=f"Evaluating {evaluation_name}",
    )
    output = Path(args.output or checkpoint_path.parent / f"metrics_{args.split}.json")
    save_metrics(metrics, output)
    print(f"Metrics: {output}")
    if selection is not None:
        selection_path = output.with_name(f"{output.stem}_selection.json")
        selection_path.write_text(
            json.dumps(selection, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"Selection: {selection_path} "
            f"({selection['sequence_count']} sequences, {selection['window_count']} windows)"
        )
    if not args.no_plots:
        plot_dir = Path(args.plot_dir or checkpoint_path.parent / f"plots_{args.split}")
        plot_paths = save_evaluation_plots(metrics, plot_dir)
        print(f"Plots: {plot_dir} ({len(plot_paths)} files)")


if __name__ == "__main__":
    main()
