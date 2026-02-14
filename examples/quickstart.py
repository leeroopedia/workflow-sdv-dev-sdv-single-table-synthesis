#!/usr/bin/env python3
"""Quickstart example: synthesize data from the SDV demo dataset.

This self-contained script demonstrates the full single-table synthesis
pipeline in ~30 lines. Run it directly to see SDV in action:

    python examples/quickstart.py
"""

from sdv.datasets.demo import download_demo
from sdv.evaluation.single_table import evaluate_quality
from sdv.single_table import GaussianCopulaSynthesizer

# 1. Load a demo dataset
data, metadata = download_demo(
    modality="single_table",
    dataset_name="fake_hotel_guests",
)
print(f"Real data: {data.shape[0]} rows, {data.shape[1]} columns")

# 2. Create and fit a synthesizer
synthesizer = GaussianCopulaSynthesizer(metadata)
synthesizer.fit(data)
print("Synthesizer fitted.")

# 3. Generate synthetic data
synthetic_data = synthesizer.sample(num_rows=500)
print(f"Synthetic data: {synthetic_data.shape[0]} rows")

# 4. Evaluate quality
report = evaluate_quality(
    real_data=data,
    synthetic_data=synthetic_data,
    metadata=metadata,
)
print(f"Overall quality score: {report.get_score() * 100:.1f}%")

# 5. Save for later
synthesizer.save("demo_synthesizer.pkl")
print("Synthesizer saved to demo_synthesizer.pkl")
