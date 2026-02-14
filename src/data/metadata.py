"""Metadata detection and loading utilities.

Metadata describes the schema of a table: column data types, primary keys,
and anonymization settings. It can be auto-detected from a DataFrame or
loaded from a pre-defined JSON file.
"""

import logging
from typing import Optional

import pandas as pd
from sdv.metadata.metadata import Metadata

logger = logging.getLogger(__name__)


def detect_metadata(
    data: pd.DataFrame,
    table_name: str = "table",
    infer_sdtypes: bool = True,
    infer_keys: str = "primary_only",
) -> Metadata:
    """Auto-detect metadata from a DataFrame.

    Inspects column values to infer semantic data types (numerical,
    categorical, datetime, boolean, id) and optionally identifies primary
    keys.

    Args:
        data: The source DataFrame.
        table_name: Logical name for the table in metadata.
        infer_sdtypes: Whether to auto-detect column types.
        infer_keys: Key inference mode. ``"primary_only"`` detects primary
            keys; ``None`` skips key detection.

    Returns:
        A ``Metadata`` instance describing the table schema.
    """
    logger.info("Auto-detecting metadata for table '%s' ...", table_name)
    metadata = Metadata.detect_from_dataframe(
        data=data,
        table_name=table_name,
        infer_sdtypes=infer_sdtypes,
        infer_keys=infer_keys,
    )
    logger.info("Metadata detected with %d columns", len(data.columns))
    return metadata


def load_metadata_from_json(
    filepath: str,
    single_table_name: Optional[str] = None,
) -> Metadata:
    """Load metadata from a JSON file.

    Args:
        filepath: Path to the metadata JSON file.
        single_table_name: Optional table name when the JSON describes a
            single table within a multi-table metadata file.

    Returns:
        A ``Metadata`` instance.
    """
    logger.info("Loading metadata from %s ...", filepath)
    metadata = Metadata.load_from_json(
        filepath=filepath,
        single_table_name=single_table_name,
    )
    logger.info("Metadata loaded successfully")
    return metadata
