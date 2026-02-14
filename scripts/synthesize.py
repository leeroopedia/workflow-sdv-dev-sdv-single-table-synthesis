#!/usr/bin/env python3
"""Run the full single-table synthesis pipeline.

Loads data, detects metadata, trains a synthesizer, generates synthetic
rows, evaluates quality, and saves the fitted model.

Usage:
    python scripts/synthesize.py
    python scripts/synthesize.py --config config/default.yaml
    python scripts/synthesize.py --synthesizer CTGAN --num-rows 1000
    python scripts/synthesize.py --csv data/my_table.csv --num-rows 500
    python scripts/synthesize.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.loader import load_csv_data, load_demo_data
from src.data.metadata import detect_metadata, load_metadata_from_json
from src.evaluation.quality import evaluate, run_diagnostics
from src.models.synthesizer import SYNTHESIZER_MAP, create_synthesizer
from src.utils.config import load_config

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
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Path to a CSV file (overrides demo dataset)",
    )
    parser.add_argument(
        "--demo-dataset",
        type=str,
        default=None,
        help='Demo dataset name (default: "fake_hotel_guests")',
    )
    parser.add_argument(
        "--synthesizer",
        type=str,
        choices=list(SYNTHESIZER_MAP.keys()),
        default=None,
        help="Synthesizer type (default: GaussianCopula)",
    )
    parser.add_argument(
        "--num-rows",
        type=int,
        default=None,
        help="Number of synthetic rows to generate (default: 500)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Training epochs for neural synthesizers",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help='Output directory (default: "output")',
    )
    parser.add_argument(
        "--skip-evaluation",
        action="store_true",
        help="Skip quality evaluation step",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    # --- Step 1: Load data ------------------------------------------------
    logger.info("=" * 60)
    logger.info("Step 1: Loading data")
    logger.info("=" * 60)

    csv_path = args.csv or cfg["data"].get("csv_path")
    demo_name = args.demo_dataset or cfg["data"].get("demo_dataset", "fake_hotel_guests")

    if csv_path:
        data = load_csv_data(csv_path)
        metadata = None
    else:
        data, metadata = load_demo_data(dataset_name=demo_name)

    # --- Step 2: Define or detect metadata --------------------------------
    logger.info("=" * 60)
    logger.info("Step 2: Defining metadata")
    logger.info("=" * 60)

    meta_json = cfg["metadata"].get("json_path")
    if meta_json:
        metadata = load_metadata_from_json(meta_json)
    elif metadata is None:
        metadata = detect_metadata(
            data,
            infer_sdtypes=cfg["metadata"].get("infer_sdtypes", True),
            infer_keys=cfg["metadata"].get("infer_keys", "primary_only"),
        )
    else:
        logger.info("Using metadata from demo dataset")

    # --- Step 3: Initialize synthesizer -----------------------------------
    logger.info("=" * 60)
    logger.info("Step 3: Initializing synthesizer")
    logger.info("=" * 60)

    synth_cfg = cfg.get("synthesizer", {})
    synth_type = args.synthesizer or synth_cfg.get("type", "GaussianCopula")
    epochs = args.epochs or synth_cfg.get("epochs", 300)

    synthesizer = create_synthesizer(
        metadata=metadata,
        synthesizer_type=synth_type,
        enforce_min_max_values=synth_cfg.get("enforce_min_max_values", True),
        enforce_rounding=synth_cfg.get("enforce_rounding", True),
        locales=synth_cfg.get("locales", ["en_US"]),
        default_distribution=synth_cfg.get("default_distribution", "beta"),
        numerical_distributions=synth_cfg.get("numerical_distributions"),
        epochs=epochs,
        batch_size=synth_cfg.get("batch_size", 500),
        embedding_dim=synth_cfg.get("embedding_dim", 128),
        generator_dim=synth_cfg.get("generator_dim"),
        discriminator_dim=synth_cfg.get("discriminator_dim"),
        enable_gpu=synth_cfg.get("enable_gpu", True),
    )

    # --- Step 4: Fit synthesizer ------------------------------------------
    logger.info("=" * 60)
    logger.info("Step 4: Fitting synthesizer on real data")
    logger.info("=" * 60)

    synthesizer.fit(data)
    logger.info("Synthesizer fitted successfully")

    # --- Step 5: Sample synthetic data ------------------------------------
    logger.info("=" * 60)
    logger.info("Step 5: Sampling synthetic data")
    logger.info("=" * 60)

    sample_cfg = cfg.get("sampling", {})
    num_rows = args.num_rows or sample_cfg.get("num_rows", 500)

    synthetic_data = synthesizer.sample(
        num_rows=num_rows,
        max_tries_per_batch=sample_cfg.get("max_tries_per_batch", 100),
        batch_size=sample_cfg.get("batch_size"),
    )
    logger.info("Generated %d synthetic rows", len(synthetic_data))

    # --- Step 6: Evaluate quality -----------------------------------------
    if not args.skip_evaluation:
        logger.info("=" * 60)
        logger.info("Step 6: Evaluating synthetic data quality")
        logger.info("=" * 60)

        eval_cfg = cfg.get("evaluation", {})
        quality_report = evaluate(
            real_data=data,
            synthetic_data=synthetic_data,
            metadata=metadata,
            verbose=eval_cfg.get("verbose", True),
        )
        diagnostic_report = run_diagnostics(
            real_data=data,
            synthetic_data=synthetic_data,
            metadata=metadata,
            verbose=eval_cfg.get("verbose", True),
        )

    # --- Step 7: Save outputs ---------------------------------------------
    logger.info("=" * 60)
    logger.info("Step 7: Saving synthesizer and synthetic data")
    logger.info("=" * 60)

    out_cfg = cfg.get("output", {})
    output_dir = Path(args.output_dir or out_cfg.get("dir", "output"))
    output_dir.mkdir(parents=True, exist_ok=True)

    synth_path = output_dir / out_cfg.get("synthesizer_filename", "synthesizer.pkl")
    synthesizer.save(str(synth_path))
    logger.info("Synthesizer saved to %s", synth_path)

    csv_out = output_dir / out_cfg.get("synthetic_data_filename", "synthetic_data.csv")
    synthetic_data.to_csv(str(csv_out), index=False)
    logger.info("Synthetic data saved to %s", csv_out)

    logger.info("=" * 60)
    logger.info("Pipeline complete!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
