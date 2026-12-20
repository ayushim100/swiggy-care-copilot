# Swiggy Care Copilot

## Overview

One Python repository that helps a food-delivery care team act before customers complain. It is built in six connected parts:

| Part | What it does | Main code | Report |
|---|---|---|---|
| A | Data audit, cleaning (`clean_orders`) and feature engineering (`build_features`) | `src/data.py`, `src/eda.py`, `src/features.py` | `docs/data_audit.md`, `docs/eda_findings.md` |
| B | Customer segments (K-Means) and the refund-risk model (logistic regression, random forest, XGBoost; tuning, cost-based threshold, fairness, versioning) | `src/segments.py`, `src/train.py`, `src/predict.py` | `docs/modelling_report.md`, `models/model_registry.md` |
| C | Ticket cleaning, TF-IDF and two ticket classifiers (TF-IDF + logistic regression; MiniLM embeddings + PyTorch MLP) | `src/text.py` | `docs/text_report.md` |
| D | Policy retrieval (RAG) over the care handbook with a deterministic mock LLM that cites the policy ID | `src/rag.py`, `src/llm.py`, `prompts/system_prompt.md` | `docs/rag_report.md` |
| E | A tool-using care agent with memory (buffer, key facts, vector recall) | `src/tools.py`, `src/memory.py`, `src/agent.py`, `src/agent_eval.py` | `docs/agent_report.md` |
| F | FastAPI service, request log, batch vs real-time prediction, this model card | `app.py`, `src/api_log.py` | `docs/api_log.md` |

Each later part imports the earlier ones: the agent (E) and the API (F) use `clean_orders`/`build_features` (A), `model_v2.pkl` and
`RISK_THRESHOLD` (B), `classify_ticket` (C) and `retrieve`/`build_prompt`/`mock_llm` (D).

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

`src/__init__.py` sets `OMP_NUM_THREADS=1`: on macOS, PyTorch and XGBoost each load their own OpenMP library and crash together
otherwise. This does not change any result (retraining with and without it gives byte-identical refund-risk models).

## How to reproduce

Run from the repository root, in this order (each step reads the files written by the steps before it):

```bash
python src/generate_data.py      # data/raw/orders.csv, tickets.csv, policies.md
python -m src.data               # Part A audit printout + data/processed/orders_clean.csv
python -m src.eda                # Part A EDA numbers (docs/eda_findings.md)
python -m src.features           # Part A data/processed/orders_features.csv
python -m src.segments           # Part B K scan, segments, orders_model.csv, customer_segments.csv, models/segmenter.pkl
python -m src.train              # Part B all models + models/model_v1.pkl, model_v2.pkl, train_output.md (about 2 minutes)
python -m src.text               # Part C classifiers + models/ticket_tfidf_v1.pkl, ticket_mlp_v1.pt, text_output.md
python -m src.rag                # Part D chunk stores in data/processed/ + retrieval evaluation (models/rag_output.md)
python -m src.llm                # Part D MIN_SCORE evidence and hallucination check (models/llm_output.md)
python -m src.agent_eval         # Part E 12-turn session, scenarios, invalid inputs (models/agent_output.md)
python -m src.predict            # Part F predict_one vs predict_batch timing + data/processed/risk_scores.csv
```

Then the API (Part F), in one terminal:

```bash
.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000
```

and in a second terminal, to write the request log (`models/api_requests.md`, pasted into `docs/api_log.md`):

```bash
python -m src.api_log
```

Seeds are fixed (`SEED = 2604` in the generator, `random_state=42` everywhere else), so the reports can be regenerated. Re-runs
can differ by floating-point rounding in the K-Means centres, MLP weights and stored embeddings (below 0.00001; no reported result
changes). Run dates and response times will also differ.

## Repository layout

```text
README.md, requirements.txt, app.py          project entry points (app.py = FastAPI service, Part F)
data/raw/                                    generator output, never edited: orders.csv, tickets.csv, policies.md
data/processed/                              derived files: orders_clean.csv, orders_features.csv, orders_model.csv,
                                             customer_segments.csv, policy_store.json, policy_store_fixed.json, risk_scores.csv
notebooks/                                   optional exploration (none needed; all results come from src/)
src/generate_data.py                         the data generator, unchanged
src/data.py, src/eda.py, src/features.py     Part A
src/segments.py, src/train.py, src/predict.py   Part B (predict.py also Part F)
src/text.py                                  Part C
src/rag.py, src/llm.py                       Part D
src/tools.py, src/memory.py, src/agent.py, src/agent_eval.py   Part E
src/api_log.py                               Part F request log
models/                                      model_v1.pkl, model_v2.pkl, segmenter.pkl, ticket_tfidf_v1.pkl, ticket_mlp_v1.pt,
                                             feature_meta.json, metrics.json, model_registry.md, and the raw text output of
                                             the Part B to F scripts (*_output.md, api_requests.md, predict_timing.txt)
prompts/system_prompt.md                     static part of the RAG prompt (Constraint, Format, Example)
docs/                                        the seven written reports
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
| FastAPI / uvicorn / pydantic | 0.167.0 / 0.56.0 / 2.14.4 |

The generated data matches the brief's reference table exactly: orders.csv 4,080 × 21 with 80 exact duplicates (4,000 unique
orders, 1,048 customers), 169 / 195 missing `restaurant_rating` / `customer_age` cells (165 / 189 after de-duplication), 427
refunds (10.675 %); tickets.csv 900 rows (150 per category); policies.md P01 to P12. The agent scenario orders also match
(ORD000266: promised 30, actual 134 minutes, and so on).

scikit-learn 1.10 replaced `LogisticRegression(penalty=..., C=...)` with `l1_ratio=...` and `alpha=1/C`; the code uses the new
names (see `docs/modelling_report.md`, section 7).

## Results summary

All numbers are copied from the reports; test sets are the 20 % stratified hold-outs (`random_state=42`).

| part | model / method | metric | value | source |
|---|---|---|--:|---|
| B | Champion: tuned XGBoost (`model_v2.pkl`) | test ROC AUC | 0.7985 | `docs/modelling_report.md` §5 |
| B | Champion | CV average precision / CV ROC AUC (5-fold, train) | 0.4105 / 0.7751 | §5 |
| B | Champion at `RISK_THRESHOLD = 0.2` | precision / recall / F1 (test) | 0.2035 / 0.8235 / 0.3263 | §6 |
| B | Champion at threshold 0.5 | precision / recall / F1 (test) | 0.4848 / 0.3765 / 0.4238 | §5 |
| B | Champion at 0.2 | total test cost (FP INR 15, FN INR 120) | INR 5,910 | §6 |
| B | Always "no refund" baseline | test accuracy | 0.8938 | §3 |
| C | TF-IDF + logistic regression (`ticket_tfidf_v1.pkl`) | test macro-F1 | 0.9554 | `docs/text_report.md` §4 |
| C | MiniLM embeddings + PyTorch MLP (`ticket_mlp_v1.pt`, used for routing) | test macro-F1 | 0.9778 | §5 |
| D | Semantic retrieval, section chunks | hit@1 / hit@3 (12 questions) | 10/12 (83.3 %) / 11/12 (91.7 %) | `docs/rag_report.md` §4 |
| D | Semantic retrieval, 200-character chunks | hit@1 / hit@3 | 10/12 (83.3 %) / 11/12 (91.7 %) | §4 |
| D | Keyword baseline, section chunks | hit@1 / hit@3 | 5/12 (41.7 %) / 8/12 (66.7 %) | §4 |
| D | `answer()` with `MIN_SCORE = 0.20` | correct policy / out-of-scope refused | 10/12 / 3/3 | §6 |
| E | Agent scenarios | expected result | 8/8 | `docs/agent_report.md` §6 |

## Model card

**Model:** `models/model_v2.pkl`, XGBoost classifier (229 trees, depth 2, learning rate 0.0174, `scale_pos_weight` 3) tuned with
`RandomizedSearchCV` (30 settings, 5-fold CV, average precision), served with `RISK_THRESHOLD = 0.2`. Ticket routing uses
`models/ticket_mlp_v1.pt`; policy answers use retrieval over `data/raw/policies.md`.

**Intended use.** Rank delivered orders by the chance that the customer will ask for a refund, so care staff can make a proactive
check (a call, an apology, a credit) before a complaint. Output is a probability and a flag, used to prioritise human work. It is
**not** intended to deny refunds, judge customers, or decide anything automatically about a person.

**Data.** Synthetic orders produced by `src/generate_data.py` (seed 2604): 4,000 unique orders from 1,048 customers in 10 Indian
cities (January to June 2026), 10.675 % refund requests. The refund label was generated from delay, restaurant rating, item count,
wallet payment and tenure, so real behaviour will differ. Training: 3,200 orders; test: 800 orders.

**Metrics (test set).** ROC AUC 0.7985. At the chosen threshold 0.2: recall 0.8235 (70 of 85 refunds flagged), precision 0.2035,
F1 0.3263, 344 of 800 orders flagged, total cost INR 5,910 under the FP INR 15 / FN INR 120 cost model (the cheapest of 0.2 to 0.5).
Cross-validated ROC AUC 0.7751 ± 0.0297.

**Fairness findings (city tier, test set, threshold 0.2).** Share predicted risky: Metro 0.4038 vs Tier-2 0.5301 (gap 0.1263);
recall 0.8209 vs 0.8333 (gap 0.0124); precision 0.2148 vs 0.1705 (gap 0.0444). Tier-2 orders are flagged more often, partly because
they really are later and refunded more (13.1 % vs 10.1 %). Recall is nearly equal. Tier-2 has only 166 test orders and 18
refunds, so these gaps are indicative only. Mitigation if needed: separate thresholds per tier or re-weighting. Across membership
levels and segments precision is similar (0.18 to 0.22), but recall for Basic members / new occasional customers is 0.67 vs about 0.85 for others (only 15 positives); this is the gap to watch.

**Known limitations.**
- Synthetic data; performance on real orders is unknown until the model is retrained and validated on real data.
- Features such as `actual_delivery_min` are only known after delivery, so the model scores delivered orders, not orders in flight.
- The threshold 0.2 was chosen on the test set (stated in the report), so the INR 5,910 cost is optimistic.
- Precision at 0.2 is about 20 %: four of five flagged orders would not have been refunded. That is acceptable only because a check
  is cheap; it would not be acceptable for any action that harms the customer.
- Imputation medians, the IQR fence and the customer segments were computed on all 4,000 orders before the split (known simplification).
- Retrieval misses 2 of 12 labelled policy questions at top-1 (P01 "after an hour", P12 "three days"); the agent cites the policy it
  used, so a reviewer can spot this.

**Human-oversight rule.** The model only adds orders to a review list. A care executive must review (1) every order flagged as high
risk before any refund is rejected or any account action is taken (handbook policy P12), (2) any compensation above the P01 amounts,
and (3) every agent answer the customer disputes. The agent never approves or rejects a refund by itself.

## Monitoring and retraining

| signal | how it is measured | retraining / review trigger |
|---|---|---|
| Refund rate | weekly share of orders with a refund request (baseline 10.675 %) | outside 8 % to 13.5 % for two weeks in a row, or Tier-2 vs Metro rate gap above 5 points |
| Distribution of delivery delays | weekly `delay_min` distribution vs training (mean 14.41 minutes, 8.62 % of orders ≥ 30 minutes late) | population stability index above 0.2, or mean delay moves by more than 5 minutes |
| Model quality on labelled recent orders | ROC AUC and recall at 0.2 once refund labels arrive (about 7 days later) | ROC AUC below 0.75 or recall below 0.70 for a month |
| Ticket category mix | weekly share of each of the six categories from `classify_ticket` (training: 16.7 % each) | any category moves by more than 10 points, or mean routing confidence falls below 0.80; re-label 200 tickets and retrain |
| Policy answer refusals | share of `/ask` policy questions answered "No policy found" | above 15 % in a week, or any handbook edit (rebuild the policy store the same day) |
| Fairness gap | predicted-risky share and recall by city tier | demographic-parity gap above 0.15 or recall gap above 0.10 |

## Versioning

- **Git** holds everything small and text-like that people review: all code (`src/`, `app.py`), the generator, `requirements.txt`,
  prompts, reports, the model registry and metrics. In this course project the data (2.4 MB) and models (under 1 MB) are also in Git
  because the brief requires one self-contained repository.
- **A data-and-model version control system such as DVC** should hold the large or frequently regenerated binaries in a real
  deployment: `data/raw/*`, `data/processed/*`, `models/*.pkl`, `models/*.pt` and the policy vector stores. Git would store only the
  small DVC pointer files (with content hashes), and the files themselves would live in remote storage.
- **Why code alone cannot reproduce a model:** a trained model is a function of the code *and* the exact data version (and library
  versions and seeds). If the orders file changes (new rows, a different cleaning median, a fixed label), the same `train.py` produces a
  different model. Only by recording which data version (hash) each model was trained on, as `models/model_registry.md` does for
  `data/processed/orders_model.csv`, can a model be rebuilt or audited later.

## Responsible AI checklist

| # | item | status | evidence |
|--:|---|---|---|
| 1 | Data representativeness | **not met** | The data is synthetic (stated in the model card); its 10 cities and two tiers are covered, but it is not a sample of real customers, so representativeness of real Swiggy orders cannot be claimed. Group sizes are reported in `docs/eda_findings.md` (d). |
| 2 | Missing data and outliers handled | met | `docs/data_audit.md` §4 (median imputation of 165 ratings and 189 ages, 80 duplicates removed, 410 high-value orders flagged not deleted) |
| 3 | Bias evaluated on all groups | met | `docs/modelling_report.md` §8: demographic parity, recall and precision for both city tiers, all three membership levels, both weather groups and all three customer segments (one gap to watch: recall 0.67 for Basic / new customers, 15 positives) |
| 4 | Stability under cross-validation | met | `docs/modelling_report.md` §4 and §5 (5-fold stratified CV, mean ± std, train-vs-CV overfitting gaps) |
| 5 | Explainability | met | `docs/modelling_report.md` §7 (L1/L2 coefficients, impurity and permutation importance); the agent trace (`docs/agent_report.md`) shows every thought, tool call and cited policy |
| 6 | Privacy | met | Synthetic data only; no names or contact details in the order data; the API keeps session memory in process only and runs on localhost; no secrets in the repository |
| 7 | Human oversight for high-risk decisions | met | Model card, "Human-oversight rule"; the agent has no tool that approves or rejects a refund (`docs/agent_report.md` §1) |
| 8 | Continuous monitoring | met (as a plan) | "Monitoring and retraining" section above, with six signals and triggers; not running automatically, as there is no deployment |
