"""Synthesizer factory and lifecycle helpers.

Provides a unified interface for creating any of the four SDV single-table
synthesizers: GaussianCopula, CTGAN, TVAE, and CopulaGAN.
"""

import logging
from typing import Any, Dict, Optional

from sdv.metadata.metadata import Metadata
from sdv.single_table import (
    CopulaGANSynthesizer,
    CTGANSynthesizer,
    GaussianCopulaSynthesizer,
    TVAESynthesizer,
)

logger = logging.getLogger(__name__)

SYNTHESIZER_MAP = {
    "GaussianCopula": GaussianCopulaSynthesizer,
    "CTGAN": CTGANSynthesizer,
    "TVAE": TVAESynthesizer,
    "CopulaGAN": CopulaGANSynthesizer,
}


def create_synthesizer(
    metadata: Metadata,
    synthesizer_type: str = "GaussianCopula",
    enforce_min_max_values: bool = True,
    enforce_rounding: bool = True,
    locales: Optional[list] = None,
    # GaussianCopula-specific
    default_distribution: Optional[str] = "beta",
    numerical_distributions: Optional[Dict[str, str]] = None,
    # CTGAN/TVAE/CopulaGAN-specific
    epochs: int = 300,
    batch_size: int = 500,
    embedding_dim: int = 128,
    generator_dim: Optional[tuple] = None,
    discriminator_dim: Optional[tuple] = None,
    enable_gpu: bool = True,
) -> Any:
    """Create and return a synthesizer instance.

    Args:
        metadata: SDV ``Metadata`` describing the table schema.
        synthesizer_type: One of ``"GaussianCopula"``, ``"CTGAN"``,
            ``"TVAE"``, or ``"CopulaGAN"``.
        enforce_min_max_values: Clip sampled values to training range.
        enforce_rounding: Round numerical values like originals.
        locales: Locales for anonymized faker columns.
        default_distribution: Default univariate distribution for
            GaussianCopula (e.g. ``"beta"``, ``"norm"``).
        numerical_distributions: Per-column distribution overrides for
            GaussianCopula.
        epochs: Training epochs for neural synthesizers.
        batch_size: Training batch size for neural synthesizers.
        embedding_dim: Embedding dimension for CTGAN/CopulaGAN.
        generator_dim: Generator layer sizes for CTGAN/CopulaGAN.
        discriminator_dim: Discriminator layer sizes for CTGAN/CopulaGAN.
        enable_gpu: Whether to use GPU acceleration for neural synthesizers.

    Returns:
        An unfitted synthesizer instance.

    Raises:
        ValueError: If *synthesizer_type* is not recognized.
    """
    if synthesizer_type not in SYNTHESIZER_MAP:
        raise ValueError(
            f"Unknown synthesizer type '{synthesizer_type}'. "
            f"Choose from: {list(SYNTHESIZER_MAP.keys())}"
        )

    locales = locales or ["en_US"]
    generator_dim = tuple(generator_dim) if generator_dim else (256, 256)
    discriminator_dim = tuple(discriminator_dim) if discriminator_dim else (256, 256)

    cls = SYNTHESIZER_MAP[synthesizer_type]
    common_kwargs = {
        "metadata": metadata,
        "enforce_min_max_values": enforce_min_max_values,
        "enforce_rounding": enforce_rounding,
        "locales": locales,
    }

    if synthesizer_type == "GaussianCopula":
        kwargs = {
            **common_kwargs,
            "default_distribution": default_distribution,
            "numerical_distributions": numerical_distributions,
        }
    else:
        kwargs = {
            **common_kwargs,
            "epochs": epochs,
            "batch_size": batch_size,
        }
        if synthesizer_type in ("CTGAN", "CopulaGAN"):
            kwargs.update(
                {
                    "embedding_dim": embedding_dim,
                    "generator_dim": generator_dim,
                    "discriminator_dim": discriminator_dim,
                    "enable_gpu": enable_gpu,
                }
            )

    logger.info("Creating %s synthesizer", synthesizer_type)
    return cls(**kwargs)
