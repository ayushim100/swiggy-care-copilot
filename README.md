# Swiggy Care Copilot

## Overview

One Python repository that helps a food-delivery care team act before customers complain: flag orders likely to end in a
refund, route incoming tickets, and answer policy questions from the care handbook. It is built in six connected parts
(A to F); this README is extended as each part is added.

| Part | What it does | Main code | Report |
|---|---|---|---|
| A | Data audit, cleaning (`clean_orders`) and feature engineering (`build_features`) | `src/data.py`, `src/eda.py`, `src/features.py` | `docs/data_audit.md`, `docs/eda_findings.md` |

All data is **synthetic**, produced by `src/generate_data.py` with a fixed seed. It is not Swiggy's data and contains no real
customer information. No paid service or API key is used. Money is in INR everywhere.

## Setup

Tested on macOS (Apple Silicon) with Python 3.13.13. Everything runs on a laptop CPU.

```bash
brew install libomp
```

```bash
python3.13 -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

## How to reproduce

Run from the repository root, in this order (each step reads the files written by the step before it):

```bash
python src/generate_data.py      # data/raw/orders.csv, tickets.csv, policies.md
python -m src.data               # audit printout + data/processed/orders_clean.csv
python -m src.eda                # EDA numbers used in docs/eda_findings.md
python -m src.features           # data/processed/orders_features.csv
```

The generator seed is fixed (`SEED = 2604`), so every file and number can be regenerated exactly.

## Repository layout

```text
README.md, requirements.txt                  project entry points
data/raw/                                    generator output, never edited: orders.csv, tickets.csv, policies.md
data/processed/                              derived files: orders_clean.csv, orders_features.csv
notebooks/                                   optional exploration (not needed; all results come from src/)
src/generate_data.py                         the data generator, unchanged
src/data.py, src/eda.py, src/features.py     Part A: read / audit / clean, EDA, feature engineering
docs/                                        written reports: data_audit.md, eda_findings.md
```

## Versions used

| item | version |
|---|---|
| Python | 3.13.13 (macOS 26, Apple M3 Pro, CPU only) |
| NumPy | 2.5.5 |
| pandas | 3.1.2 (the brief's reference run used 3.1.1) |

The generated data matches the brief's reference table exactly: orders.csv 4,080 × 21 with 80 exact duplicates (4,000 unique
orders, 1,048 customers), 169 / 195 missing `restaurant_rating` / `customer_age` cells (165 / 189 after de-duplication), 427
refunds (10.675 %); tickets.csv 900 rows (150 per category); policies.md P01 to P12.
