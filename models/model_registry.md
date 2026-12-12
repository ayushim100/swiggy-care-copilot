# Model registry

Metrics are on the Part B test set (800 orders, 20 % stratified hold-out, `random_state=42`) and come from
`python -m src.train` (see `models/train_output.md` and `models/metrics.json`).

| version | file | training data file | model type | key hyperparameters | test ROC AUC | test F1 | date |
|---|---|---|---|---|--:|--:|---|
| v1 | `models/model_v1.pkl` | `data/processed/orders_model.csv` (80 % train split, 3,200 rows) | `Pipeline(StandardScaler, LogisticRegression)` | `alpha=1.0` (C = 1.0), `l1_ratio=0` (L2), solver auto, `max_iter=5000`, `random_state=42` | 0.7934 | 0.3429 (threshold 0.5) | 2026-12-11 |
| v2 | `models/model_v2.pkl` | `data/processed/orders_model.csv` (80 % train split, 3,200 rows) | `XGBClassifier` tuned with `RandomizedSearchCV` (n_iter = 30, 5-fold CV, average precision) | `n_estimators=229`, `max_depth=2`, `learning_rate=0.0174`, `subsample=0.6132`, `colsample_bytree=0.6424`, `min_child_weight=2`, `scale_pos_weight=3`, `random_state=42` | 0.7985 | 0.4238 (threshold 0.5); 0.3263 at `RISK_THRESHOLD = 0.2` | 2026-12-11 |

The served model is **v2** with `RISK_THRESHOLD = 0.2` (`src/predict.py`). Supporting artefacts: `models/feature_meta.json`
(41 feature columns in order) and `models/segmenter.pkl` (customer segment scaler + K-Means).
