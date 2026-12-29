from __future__ import annotations

import argparse

from cropfusion.config import load_config
from cropfusion.data.prepare import prepare_all


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare DSSAT/WOFOST/AquaCrop sequence caches"
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    path = prepare_all(load_config(args.config), force=args.force)
    print(f"Prepared index: {path}")


if __name__ == "__main__":
    main()

