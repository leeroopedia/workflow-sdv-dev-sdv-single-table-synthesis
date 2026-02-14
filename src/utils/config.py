"""YAML configuration loading and merging."""

import logging
from pathlib import Path
from typing import Any, Dict

import yaml

logger = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "default.yaml"


def load_config(config_path: str = None) -> Dict[str, Any]:
    """Load a YAML configuration file.

    If *config_path* is ``None``, loads the project default configuration
    from ``config/default.yaml``.

    Args:
        config_path: Optional path to a YAML config file.

    Returns:
        Dictionary of configuration values.
    """
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    logger.info("Loading config from %s", path)
    with open(path, "r") as f:
        config = yaml.safe_load(f)

    return config
