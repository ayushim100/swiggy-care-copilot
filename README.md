# Swiggy Care Copilot

## Overview

One Python repository that helps a food-delivery care team act before customers complain: flag orders likely to end in a
refund, route incoming tickets, and answer policy questions from the care handbook. It is built in six connected parts
(A to F); this README is extended as each part is added.

| Part | What it does | Main code | Report |
|---|---|---|---|
| A | Data audit, cleaning (`clean_orders`) and feature engineering (`build_features`) | `src/data.py`, `src/eda.py`, `src/features.py` | `docs/data_audit.md`, `docs/eda_findings.md` |
| B | Customer segments (K-Means) and the refund-risk model (logistic regression, random forest, XGBoost; tuning, cost-based threshold, fairness, versioning) | `src/segments.py`, `src/train.py`, `src/predict.py` | `docs/modelling_report.md`, `models/model_registry.md` |
| C | Ticket cleaning, TF-IDF and two ticket classifiers (TF-IDF + logistic regression; MiniLM embeddings + PyTorch MLP) | `src/text.py` | `docs/text_report.md` |
| D | Policy retrieval (RAG) over the care handbook with a deterministic mock LLM that cites the policy ID | `src/rag.py`, `src/llm.py`, `prompts/system_prompt.md` | `docs/rag_report.md` |
| E | A tool-using care agent with memory (buffer, key facts, vector recall) | `src/tools.py`, `src/memory.py`, `src/agent.py`, `src/agent_eval.py` | `docs/agent_report.md` |

All data is **synthetic**, produced by `src/generate_data.py` with a fixed seed. It is not Swiggy's data and contains no real
customer information. No paid service, API key or LLM API is used; the "LLM" is a deterministic Python function (`mock_llm`).
Money is in INR everywhere.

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

```bash
python -c "import nltk; nltk.download('wordnet')"
```

The WordNet download is only used for the stemming-vs-lemmatization comparison table in Part C. The sentence-embedding model
`all-MiniLM-L6-v2` is downloaded once from the public Hugging Face model hub on first use (no key needed) and then cached locally.

## How to reproduce

Run from the repository root, in this order (each step reads the files written by the step before it):

```bash
python src/generate_data.py      # data/raw/orders.csv, tickets.csv, policies.md
python -m src.data               # audit printout + data/processed/orders_clean.csv
python -m src.eda                # EDA numbers used in docs/eda_findings.md
python -m src.features           # data/processed/orders_features.csv
python -m src.segments           # K scan, segments, orders_model.csv, customer_segments.csv, models/segmenter.pkl
python -m src.train              # all Part B models + models/model_v1.pkl, model_v2.pkl, train_output.md (about 2 minutes)
python -m src.text               # Part C classifiers + models/ticket_tfidf_v1.pkl, ticket_mlp_v1.pt, text_output.md
python -m src.rag                # Part D chunk stores in data/processed/ + retrieval evaluation (models/rag_output.md)
python -m src.llm                # Part D MIN_SCORE evidence and hallucination check (models/llm_output.md)
python -m src.agent_eval         # Part E 12-turn session, scenarios, invalid inputs (models/agent_output.md)
```

Seeds are fixed (`SEED = 2604` in the generator, `random_state=42` everywhere else), so every file and number can be regenerated.

`src/__init__.py` sets `OMP_NUM_THREADS=1`: on macOS, PyTorch and XGBoost each load their own OpenMP library and crash when
loaded together otherwise. It does not change any result.

## Repository layout

```text
README.md, requirements.txt                  project entry points
data/raw/                                    generator output, never edited: orders.csv, tickets.csv, policies.md
data/processed/                              derived files: orders_clean.csv, orders_features.csv, orders_model.csv,
                                             customer_segments.csv, policy_store.json, policy_store_fixed.json
notebooks/                                   optional exploration (not needed; all results come from src/)
src/generate_data.py                         the data generator, unchanged
src/data.py, src/eda.py, src/features.py     Part A: read / audit / clean, EDA, feature engineering
src/segments.py, src/train.py, src/predict.py   Part B: segments, model training, load_model / predict_one / predict_batch
src/text.py                                  Part C: ticket cleaning, TF-IDF, classify_ticket
src/rag.py, src/llm.py                       Part D: chunking, vector store, retrieve; build_prompt, mock_llm
src/tools.py, src/memory.py, src/agent.py, src/agent_eval.py   Part E: agent tools, memory, agent loop, evaluation
prompts/system_prompt.md                     static part of the RAG prompt (Constraint, Format, Example)
models/                                      segmenter.pkl, model_v1.pkl, model_v2.pkl, ticket_tfidf_v1.pkl, ticket_mlp_v1.pt,
                                             feature_meta.json, metrics.json, model_registry.md, and the raw output of
                                             src.train, src.text, src.rag, src.llm and src.agent_eval (*_output.md)
docs/                                        written reports: data_audit.md, eda_findings.md, modelling_report.md, text_report.md,
                                             rag_report.md, agent_report.md
```

## Versions used

| item | version |
|---|---|
| Python | 3.13.13 (macOS 26, Apple M3 Pro, CPU only) |
| NumPy | 2.5.5 |
| pandas | 3.1.2 (the brief's reference run used 3.1.1) |
| scikit-learn | 1.10.0 |
| XGBoost | 3.4.1 |
| PyTorch | 2.15.0 |
| sentence-transformers | 6.3.0 |

The generated data matches the brief's reference table exactly: orders.csv 4,080 × 21 with 80 exact duplicates (4,000 unique
orders, 1,048 customers), 169 / 195 missing `restaurant_rating` / `customer_age` cells (165 / 189 after de-duplication), 427
refunds (10.675 %); tickets.csv 900 rows (150 per category); policies.md P01 to P12. The agent scenario orders also match
(ORD000266: promised 30, actual 134 minutes, and so on).

scikit-learn 1.10 replaced `LogisticRegression(penalty=..., C=...)` with `l1_ratio=...` and `alpha=1/C`; the code uses the new
names (see `docs/modelling_report.md`, section 7).
