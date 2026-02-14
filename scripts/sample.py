#!/usr/bin/env python3
"""Generate synthetic data from a saved synthesizer.

Loads a previously saved synthesizer from disk and generates new
synthetic rows without refitting.

Usage:
    python scripts/sample.py --model output/synthesizer.pkl --num-rows 1000
    python scripts/sample.py --model output/synthesizer.pkl --num-rows 500 --output synthetic.csv
    python scripts/sample.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sdv.single_table.base import BaseSingleTableSynthesizer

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
        "--model",
        type=str,
        required=True,
        help="Path to a saved synthesizer (.pkl file)",
    )
    parser.add_argument(
        "--num-rows",
        type=int,
        required=True,
        help="Number of synthetic rows to generate",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="synthetic_data.csv",
        help='Output CSV path (default: "synthetic_data.csv")',
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    logger.info("Loading synthesizer from %s", args.model)
    synthesizer = BaseSingleTableSynthesizer.load(args.model)
    logger.info("Synthesizer loaded: %s", type(synthesizer).__name__)

    logger.info("Generating %d synthetic rows ...", args.num_rows)
    synthetic_data = synthesizer.sample(num_rows=args.num_rows)
    logger.info("Generated %d rows", len(synthetic_data))

    synthetic_data.to_csv(args.output, index=False)
    logger.info("Saved to %s", args.output)


if __name__ == "__main__":
    main()
