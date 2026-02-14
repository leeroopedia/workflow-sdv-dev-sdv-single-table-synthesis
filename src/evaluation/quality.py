"""Quality evaluation for synthetic data.

Wraps the SDV evaluation module to produce quality reports, diagnostic
reports, and per-column visualizations comparing real and synthetic data.
"""

import logging
from typing import Optional

import pandas as pd
from sdv.evaluation.single_table import (
    evaluate_quality,
    get_column_pair_plot,
    get_column_plot,
    run_diagnostic,
)
from sdv.metadata.metadata import Metadata

logger = logging.getLogger(__name__)


def evaluate(
    real_data: pd.DataFrame,
    synthetic_data: pd.DataFrame,
    metadata: Metadata,
    verbose: bool = True,
) -> "QualityReport":
    """Generate a quality report comparing real and synthetic data.

    The report scores *Column Shapes* (marginal distribution similarity)
    and *Column Pair Trends* (bivariate relationship preservation) on a
    0-100% scale.

    Args:
        real_data: Original real data.
        synthetic_data: Generated synthetic data.
        metadata: SDV ``Metadata`` describing the table.
        verbose: Print a summary to stdout.

    Returns:
        An ``sdmetrics`` ``QualityReport`` instance.
    """
    logger.info("Evaluating synthetic data quality ...")
    report = evaluate_quality(
        real_data=real_data,
        synthetic_data=synthetic_data,
        metadata=metadata,
        verbose=verbose,
    )
    logger.info("Quality score: %.2f%%", report.get_score() * 100)
    return report


def run_diagnostics(
    real_data: pd.DataFrame,
    synthetic_data: pd.DataFrame,
    metadata: Metadata,
    verbose: bool = True,
) -> "DiagnosticReport":
    """Run a diagnostic report checking data validity and structure.

    Args:
        real_data: Original real data.
        synthetic_data: Generated synthetic data.
        metadata: SDV ``Metadata`` describing the table.
        verbose: Print a summary to stdout.

    Returns:
        An ``sdmetrics`` ``DiagnosticReport`` instance.
    """
    logger.info("Running diagnostic report ...")
    report = run_diagnostic(
        real_data=real_data,
        synthetic_data=synthetic_data,
        metadata=metadata,
        verbose=verbose,
    )
    return report


def plot_column(
    real_data: pd.DataFrame,
    synthetic_data: pd.DataFrame,
    metadata: Metadata,
    column_name: str,
    plot_type: Optional[str] = None,
):
    """Create a column distribution comparison plot.

    Args:
        real_data: Original real data.
        synthetic_data: Generated synthetic data.
        metadata: SDV ``Metadata`` describing the table.
        column_name: Column to visualize.
        plot_type: ``"bar"`` or ``"distplot"`` (``None`` auto-detects).

    Returns:
        A ``plotly.graph_objects.Figure``.
    """
    return get_column_plot(
        real_data=real_data,
        synthetic_data=synthetic_data,
        metadata=metadata,
        column_name=column_name,
        plot_type=plot_type,
    )


def plot_column_pair(
    real_data: pd.DataFrame,
    synthetic_data: pd.DataFrame,
    metadata: Metadata,
    column_names: list,
    plot_type: Optional[str] = None,
):
    """Create a bivariate distribution comparison plot.

    Args:
        real_data: Original real data.
        synthetic_data: Generated synthetic data.
        metadata: SDV ``Metadata`` describing the table.
        column_names: Pair of column names to visualize.
        plot_type: One of ``"box"``, ``"heatmap"``, ``"scatter"``,
            ``"violin"`` (``None`` auto-detects).

    Returns:
        A ``plotly.graph_objects.Figure``.
    """
    return get_column_pair_plot(
        real_data=real_data,
        synthetic_data=synthetic_data,
        metadata=metadata,
        column_names=column_names,
        plot_type=plot_type,
    )
