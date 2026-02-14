"""Data loading utilities for single-table synthesis.

Supports loading SDV demo datasets from S3 or reading custom CSV files.
"""

import logging
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
from sdv.datasets.demo import download_demo
from sdv.metadata.metadata import Metadata

logger = logging.getLogger(__name__)


def load_demo_data(
    dataset_name: str = "fake_hotel_guests",
) -> Tuple[pd.DataFrame, Metadata]:
    """Load an SDV demo dataset.

    Downloads a demo dataset from the SDV public S3 bucket. The returned
    metadata object already describes the table schema.

    Args:
        dataset_name: Name of the demo dataset (e.g. ``"fake_hotel_guests"``,
            ``"adult"``, ``"fake_companies"``).

    Returns:
        Tuple of ``(data, metadata)`` where *data* is a ``pd.DataFrame`` and
        *metadata* is an SDV ``Metadata`` instance.
    """
    logger.info("Downloading demo dataset '%s' ...", dataset_name)
    data, metadata = download_demo(
        modality="single_table",
        dataset_name=dataset_name,
    )
    logger.info(
        "Loaded %d rows and %d columns from '%s'",
        len(data),
        len(data.columns),
        dataset_name,
    )
    return data, metadata


def load_csv_data(csv_path: str) -> pd.DataFrame:
    """Load a single-table dataset from a CSV file.

    Args:
        csv_path: Path to the CSV file.

    Returns:
        A ``pd.DataFrame`` containing the loaded data.

    Raises:
        FileNotFoundError: If *csv_path* does not exist.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    logger.info("Loading data from %s ...", csv_path)
    data = pd.read_csv(csv_path)
    logger.info("Loaded %d rows and %d columns", len(data), len(data.columns))
    return data
