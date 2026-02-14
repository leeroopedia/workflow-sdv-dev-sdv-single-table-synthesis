# SDV Single-Table Synthesis

> End-to-end synthetic data generation for single-table datasets using the [Synthetic Data Vault (SDV)](https://github.com/sdv-dev/SDV) library.

## Overview

### What is this?

This workflow generates realistic synthetic data from a single tabular dataset. Given an original table (CSV or DataFrame), it learns the statistical patterns — column distributions, correlations, and constraints — and produces new rows that look and behave like real data without exposing any actual records.

### Why use this?

Real data often can't be shared due to privacy regulations, contractual obligations, or sensitivity concerns. Synthetic data solves this by providing a statistically faithful copy that is safe to share, publish, or use for development. Without this workflow, you would need to manually anonymize data (error-prone), write custom generation scripts, or work with unrealistic mock data.

### When to use this?

Use this workflow when you have **one flat table** and need to:

- Share data externally without privacy risk
- Augment a small dataset for testing or ML training
- Create realistic demo data for presentations or documentation
- Run integration tests with production-like data

**Example use cases:**
- Generate 10,000 synthetic patient records from a 500-row clinical trial dataset
- Create demo hotel booking data for a product demo
- Produce test data that matches production column types and distributions

---

## Quick Start

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-sdv-dev-sdv-single-table-synthesis.git
cd workflow-sdv-dev-sdv-single-table-synthesis
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run the full pipeline with default settings (GaussianCopula on demo data)
python scripts/synthesize.py

# Use a specific synthesizer and row count
python scripts/synthesize.py --synthesizer CTGAN --num-rows 1000

# Use your own CSV data
python scripts/synthesize.py --csv path/to/your_data.csv --num-rows 500

# Generate more rows from a saved model (no refitting)
python scripts/sample.py --model output/synthesizer.pkl --num-rows 5000
```

Or run the self-contained quickstart example:

```bash
python examples/quickstart.py
```

---

## Project Structure

```
workflow-sdv-dev-sdv-single-table-synthesis/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml            # Default pipeline parameters
├── src/
│   ├── data/
│   │   ├── loader.py           # Demo and CSV data loading
│   │   └── metadata.py         # Metadata detection and loading
│   ├── models/
│   │   └── synthesizer.py      # Synthesizer factory (all 4 model types)
│   ├── evaluation/
│   │   └── quality.py          # Quality and diagnostic reports
│   └── utils/
│       └── config.py           # YAML config loader
├── scripts/
│   ├── synthesize.py           # Full pipeline entry point
│   ├── evaluate.py             # Standalone evaluation script
│   └── sample.py               # Generate rows from saved model
└── examples/
    └── quickstart.py           # Minimal self-contained example
```

**Why this structure?** This is an ML training workflow: data loading, model fitting, inference (sampling), and evaluation are distinct concerns. Separating them into `src/data/`, `src/models/`, and `src/evaluation/` follows standard ML project conventions and makes each component independently testable and reusable.

---

## Configuration

All pipeline parameters are defined in `config/default.yaml`. Override any value via CLI flags or by passing a custom config file with `--config`.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `data.demo_dataset` | SDV demo dataset name | `"fake_hotel_guests"` |
| `data.csv_path` | Path to custom CSV (overrides demo) | `null` |
| `synthesizer.type` | Model type | `"GaussianCopula"` |
| `synthesizer.epochs` | Training epochs (neural models) | `300` |
| `synthesizer.enforce_min_max_values` | Clip values to training range | `true` |
| `sampling.num_rows` | Rows to generate | `500` |
| `output.dir` | Output directory | `"output"` |

### Synthesizer Comparison

| Synthesizer | Approach | Speed | Strengths |
|-------------|----------|-------|-----------|
| **GaussianCopula** | Statistical copula | Fast | Interpretable, good for well-behaved numerical data |
| **CTGAN** | GAN (deep learning) | Slow | Handles complex distributions, mixed types |
| **TVAE** | VAE (deep learning) | Moderate | Stable training, good general-purpose |
| **CopulaGAN** | Hybrid copula + GAN | Slow | Combines copula correlation with GAN flexibility |

---

## Detailed Usage

### Step-by-Step Guide

The pipeline follows 7 steps:

1. **Load data** — from an SDV demo dataset or a custom CSV file
2. **Define metadata** — auto-detect column types and keys, or load from JSON
3. **Initialize synthesizer** — choose model type and hyperparameters
4. **Fit** — train the model on real data
5. **Sample** — generate synthetic rows
6. **Evaluate** — score quality (Column Shapes + Column Pair Trends)
7. **Save** — persist the fitted model and synthetic CSV

### Using Custom Data

```bash
# With auto-detected metadata
python scripts/synthesize.py --csv my_data.csv

# With explicit metadata
# (first create a metadata JSON, then reference it in config)
python scripts/synthesize.py --csv my_data.csv --config my_config.yaml
```

### Standalone Evaluation

Compare any real/synthetic CSV pair:

```bash
python scripts/evaluate.py --real data/real.csv --synthetic output/synthetic_data.csv
```

### Re-sampling from a Saved Model

```bash
python scripts/sample.py --model output/synthesizer.pkl --num-rows 10000 --output large_synthetic.csv
```

### Advanced Options

```bash
# Full flag reference
python scripts/synthesize.py --help

# CTGAN with custom epochs
python scripts/synthesize.py --synthesizer CTGAN --epochs 500 --num-rows 2000

# Skip evaluation for faster iteration
python scripts/synthesize.py --skip-evaluation

# Custom output directory
python scripts/synthesize.py --output-dir results/experiment_1
```

---

## References

- [SDV Documentation](https://docs.sdv.dev/sdv) — Official SDV user guide
- [SDV GitHub Repository](https://github.com/sdv-dev/SDV) — Source code
- [The Synthetic Data Vault (Paper)](https://dai.lids.mit.edu/wp-content/uploads/2018/03/SDV.pdf) — Original research paper
- [SDMetrics](https://github.com/sdv-dev/SDMetrics) — Evaluation metrics library

---

## License

This project is provided under the [MIT License](https://opensource.org/licenses/MIT).
