"""Data loading and metadata detection."""

from src.data.loader import load_demo_data, load_csv_data
from src.data.metadata import detect_metadata, load_metadata_from_json

__all__ = [
    "load_demo_data",
    "load_csv_data",
    "detect_metadata",
    "load_metadata_from_json",
]
