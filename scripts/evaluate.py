#!/usr/bin/env python3
"""Evaluate synthetic data quality against real data.

Loads real and synthetic CSV files, generates a quality report and
diagnostic report, and prints the results.

Usage:
    python scripts/evaluate.py --real data/real.csv --synthetic output/synthetic_data.csv
    python scripts/evaluate.py --real data/real.csv --synthetic output/synthetic_data.csv --metadata metadata.json
    python scripts/evaluate.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from sdv.metadata.metadata import Metadata

from src.evaluation.quality import evaluate, run_diagnostics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--real",
        type=str,
        required=True,
        help="Path to real data CSV",
    )
    parser.add_argument(
        "--synthetic",
        type=str,
        required=True,
        help="Path to synthetic data CSV",
    )
    parser.add_argument(
        "--metadata",
        type=str,
        default=None,
        help="Path to metadata JSON (auto-detected if omitted)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    logger.info("Loading real data from %s", args.real)
    real_data = pd.read_csv(args.real)

    logger.info("Loading synthetic data from %s", args.synthetic)
    synthetic_data = pd.read_csv(args.synthetic)

    if args.metadata:
        metadata = Metadata.load_from_json(args.metadata)
    else:
        logger.info("Auto-detecting metadata from real data")
        metadata = Metadata.detect_from_dataframe(real_data)

    logger.info("Running quality evaluation ...")
    quality_report = evaluate(
        real_data=real_data,
        synthetic_data=synthetic_data,
        metadata=metadata,
    )

    logger.info("Running diagnostic report ...")
    diagnostic_report = run_diagnostics(
        real_data=real_data,
        synthetic_data=synthetic_data,
        metadata=metadata,
    )

    logger.info("Evaluation complete.")


if __name__ == "__main__":
    main()
