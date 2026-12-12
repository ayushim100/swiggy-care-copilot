# Modelling report (Part B)

Numbers come from two commands run from the repository root:

- `python -m src.segments` (task 1, customer segments)
- `python -m src.train` (tasks 2 to 9; its full output is saved verbatim in `models/train_output.md`)

Fixed seeds: `random_state=42` everywhere. The test set is the 20 % stratified hold-out from task 2; nothing
except the final threshold-cost table (task 6) was decided by looking at it.

## 1. Customer segments (`src/segments.py`)

Customer table: one row per `customer_id` (**1,048 customers**) with `orders_last_90d`, `avg_order_value_inr` and
`customer_tenure_days`, standardised with `StandardScaler`, K-Means with `random_state=42`, `n_init=10`.

|   K |   inertia |   silhouette |
|----:|----------:|-------------:|
|   2 |   1473.63 |       0.5337 |
|   3 |    465.91 |       0.7    |
|   4 |    362.45 |       0.5825 |
|   5 |    305.23 |       0.5777 |
|   6 |    260.35 |       0.4919 |

**Chosen K = 3.** Inertia has a sharp elbow at K = 3 (it falls by 68 % from K = 2 to K = 3, then only by 22 %, 16 % and
15 % for each extra cluster), so further clusters add little compactness. The silhouette score is also highest at K = 3
(0.70, clearly above every other K), meaning the three groups are both tight and well separated. Both measures agree,
and three groups are easy for the care team to act on.

Segment profile (segment labels are ordered by mean orders in the last 90 days; refund rate is at order level):

| segment | business name | customers | mean orders_last_90d | mean avg_order_value_inr | mean customer_tenure_days | orders | refund rate % |
|--:|:--|--:|--:|--:|--:|--:|--:|
| 0 | New occasional customers | 366 | 2.2 | 325.9 | 61.0 | 675 | 11.41 |
| 1 | Premium big-basket customers | 270 | 5.1 | 740.0 | 511.0 | 720 | 12.78 |
| 2 | Loyal regulars | 412 | 14.0 | 278.6 | 704.6 | 2605 | 9.90 |

Files: `data/processed/customer_segments.csv` (customer_id, segment), `data/processed/orders_model.csv` (features + segment,
4,000 rows), `models/segmenter.pkl` (scaler + K-Means + label map; `src.segments.assign_segment` scores a new customer).

## 2. Train / test split

80 / 20 split, `random_state=42`, stratified on `refund_requested`. The segment is one-hot encoded (`segment_0..2`),
as is `distance_band`; the model matrix has 41 features.

|       |   rows |   no refund (0) |   refund (1) |   refund rate % |
|:------|-------:|----------------:|-------------:|----------------:|
| train |   3200 |            2858 |          342 |         10.6875 |
| test  |    800 |             715 |           85 |         10.625  |

## 3. Baseline and the right metric

A model that always predicts "no refund" has **test accuracy 0.8938** (715 of 800).
Accuracy is a poor measure here because only about 10.6 % of orders are refunds, so a useless model that never flags a
refund already scores 89 % accuracy. What the care team needs is to find the refunds (recall) without too many false
alarms (precision), so we look at precision, recall, F1 and ROC AUC instead.

**Logistic regression** (standardised features in a `Pipeline`, so the scaler is fitted on the training part only;
threshold 0.5), test set:

|                      |   predicted 0 |   predicted 1 |
|:---------------------|--------------:|--------------:|
| actual 0 (no refund) |           713 |             2 |
| actual 1 (refund)    |            67 |            18 |

Precision 0.9000, recall 0.2118, F1 0.3429, ROC AUC 0.7934.

## 4. Ensembles and cross-validation

Random forest: 300 trees, `oob_score=True`. XGBoost: default settings. Test metrics use threshold 0.5. CV = 5-fold
stratified cross-validation (shuffle, `random_state=42`) on the training part only; train ROC AUC is scored on the same
training part the model was fitted on.

| model               |   test precision |   test recall |   test F1 |   test ROC AUC |   CV ROC AUC mean |   CV ROC AUC std |   train ROC AUC |   train − CV gap |
|:--------------------|-----------------:|--------------:|----------:|---------------:|------------------:|-----------------:|----------------:|-----------------:|
| Logistic regression |           0.9    |        0.2118 |    0.3429 |         0.7934 |            0.7675 |           0.0291 |          0.7931 |           0.0257 |
| Random forest       |           0.8947 |        0.2    |    0.3269 |         0.7202 |            0.7391 |           0.0202 |          1      |           0.2609 |
| XGBoost             |           0.7083 |        0.2    |    0.3119 |         0.7115 |            0.7079 |           0.0127 |          1      |           0.2921 |

Confusion matrices at threshold 0.5 (test): random forest TN 713, FP 2, FN 68, TP 17; XGBoost TN 708, FP 7, FN 68, TP 17.

Overfitting check:

- **Logistic regression:** train 0.7931 vs CV 0.7675, a gap of 0.026. This is small; no meaningful overfitting.
- **Random forest:** train 1.0000 vs CV 0.7391, a gap of 0.261. Fully grown trees memorise the training rows: clear overfitting.
- **XGBoost (default):** train 1.0000 vs CV 0.7079, a gap of 0.292. The default depth and 100 rounds also memorise the
  training rows: clear overfitting, the largest of the three.

Best untuned baseline by CV ROC AUC: **logistic regression** (saved as `model_v1.pkl`).

## 5. Tuning

Scoring metric for both searches: **`average_precision`** (area under the precision-recall curve). With only about 10 %
positives, ROC AUC can look good while the model still produces many false alarms; average precision focuses on how well
the positive (refund) class is ranked at the top, which is exactly what a proactive-check list needs, and it does not
depend on a fixed 0.5 threshold.

- **Random forest, `GridSearchCV`** (300 trees): `max_depth` ∈ {4, 8, None}, `min_samples_leaf` ∈ {1, 5, 10},
  `max_features` ∈ {"sqrt", 0.5}, `class_weight` ∈ {None, "balanced_subsample"} → **36 combinations** (180 fits).
- **XGBoost, `RandomizedSearchCV`** with fixed **`n_iter = 30`** (150 fits), `random_state=42`: `n_estimators` 100 to 599,
  `max_depth` 2 to 6, `learning_rate` 0.01 to 0.21, `subsample` 0.6 to 1.0, `colsample_bytree` 0.5 to 1.0,
  `min_child_weight` 1 to 9, `scale_pos_weight` ∈ {1, 3, 8.4}.

The grid evaluates 36 combinations; the randomized search evaluates 30.

best_params_:

- Random forest: `{'class_weight': None, 'max_depth': 4, 'max_features': 0.5, 'min_samples_leaf': 5}`
- XGBoost: `{'colsample_bytree': 0.6424, 'learning_rate': 0.0174, 'max_depth': 2, 'min_child_weight': 2, 'n_estimators': 229, 'scale_pos_weight': 3, 'subsample': 0.6132}`

| model                        |   combinations evaluated |   CV average_precision |   CV ROC AUC mean |   CV ROC AUC std |   test precision |   test recall |   test F1 |   test ROC AUC |
|:-----------------------------|-------------------------:|-----------------------:|------------------:|-----------------:|-----------------:|--------------:|----------:|---------------:|
| Random forest (GridSearchCV) |                       36 |                 0.4065 |            0.7678 |           0.0284 |           0.9375 |        0.1765 |    0.297  |         0.79   |
| XGBoost (RandomizedSearchCV) |                       30 |                 0.4105 |            0.7751 |           0.0297 |           0.4848 |        0.3765 |    0.4238 |         0.7985 |

Test metrics come from each search's `best_estimator_` at threshold 0.5. Tuning shrank both ensembles (depth 4 and depth 2),
which removed most of their overfitting: CV ROC AUC rose from 0.739 to 0.768 (forest) and from 0.708 to 0.775 (XGBoost).

**Champion: tuned XGBoost**, chosen because it has the higher **cross-validated** average precision (0.4105 vs 0.4065).
The choice was made on the CV score, not the test score. It is saved as `model_v2.pkl`.

## 6. Decision threshold with a cost

Cost model: each false positive costs INR 15 (a proactive check on an order that would not have been refunded), each false
negative costs INR 120 (a refund that was not prevented). Champion probabilities on the test set:

|   threshold |   TN |   FP |   FN |   TP |   precision |   recall |     F1 |   cost FP (INR) |   cost FN (INR) |   total cost (INR) |
|------------:|-----:|-----:|-----:|-----:|------------:|---------:|-------:|----------------:|----------------:|-------------------:|
|         0.2 |  441 |  274 |   15 |   70 |      0.2035 |   0.8235 | 0.3263 |            4110 |            1800 |               5910 |
|         0.3 |  576 |  139 |   35 |   50 |      0.2646 |   0.5882 | 0.365  |            2085 |            4200 |               6285 |
|         0.4 |  642 |   73 |   45 |   40 |      0.354  |   0.4706 | 0.404  |            1095 |            5400 |               6495 |
|         0.5 |  681 |   34 |   53 |   32 |      0.4848 |   0.3765 | 0.4238 |             510 |            6360 |               6870 |

The cheapest threshold is **0.2 (total INR 5,910)**, recorded as `RISK_THRESHOLD = 0.2` in `src/predict.py`. Because a missed
refund costs eight times a check, the model should flag generously. **Limitation:** this threshold was chosen on the test
set itself, so its cost of INR 5,910 is an optimistic estimate; a cleaner process would choose it on cross-validated
training predictions and keep the test set for reporting only.

## 7. Regularization and interpretation

**L1 vs L2.** scikit-learn 1.10 replaced `penalty=` and `C=` with `l1_ratio=` and `alpha=` (`alpha = 1/C`). Both models use
standardised features, the same data and the same strength `alpha = 10` (the old `C = 0.1`), with `l1_ratio = 0` for L2
and `l1_ratio = 1` for L1. Solver: **`saga`** for both, because the default `lbfgs` solver does not support L1.

| model | zero coefficients | test ROC AUC |
|---|--:|--:|
| L2 (ridge) | 0 of 41 | 0.7939 |
| L1 (lasso) | 26 of 41 | 0.7989 |

Features L1 removes (coefficient exactly 0): `order_value_inr`, `delivery_distance_km`, `promised_eta_min`,
`actual_delivery_min`, `customer_age`, `customer_tenure_days`, `is_high_value_order`, `order_month`, `order_dayofweek`,
`is_weekend`, `delay_ratio`, `value_per_item`, `membership_level_code`, `city_tier_Metro`, `city_tier_Tier-2`,
`cuisine_category_North Indian`, `cuisine_category_South Indian`, `payment_mode_Card`, `payment_mode_Cash on Delivery`,
`payment_mode_Wallet`, `weather_Clear`, `weather_Rain`, `distance_band_2-4 km`, `distance_band_4-6 km`, `segment_0`, `segment_2`.

L1 keeps `delay_min` (coefficient 1.02) and `restaurant_rating` (−0.42) as the two strongest features and drops the features
that only repeat them (`actual_delivery_min`, `delay_ratio`, `promised_eta_min`); the full L1/L2 coefficient table is in
`models/train_output.md`.

**Random forest out-of-bag score:** 0.9038 (accuracy on out-of-bag rows, untuned 300-tree forest; 0.9034 for the tuned forest).
Like test accuracy, it sits close to the 0.89 always-no-refund baseline, so it mainly confirms the forest is not worse than
the baseline on unseen rows.

**Top-10 impurity importance (untuned random forest) with test-set permutation importance (`scoring="roc_auc"`, 10 repeats):**

| feature              |   impurity importance |   permutation mean (ROC AUC drop) |   permutation std |
|:---------------------|----------------------:|------------:|-----------:|
| delay_min            |                0.1057 |      0.0187 |     0.0168 |
| delay_ratio          |                0.1023 |      0.0298 |     0.0166 |
| actual_delivery_min  |                0.0884 |      0.0024 |     0.0103 |
| value_per_item       |                0.0546 |     -0.0084 |     0.0112 |
| avg_order_value_inr  |                0.0529 |     -0.0063 |     0.0081 |
| order_value_inr      |                0.0521 |     -0.016  |     0.0075 |
| restaurant_rating    |                0.0518 |      0.0145 |     0.0106 |
| customer_tenure_days |                0.0506 |     -0.003  |     0.0046 |
| delivery_distance_km |                0.0496 |     -0.0104 |     0.0074 |
| promised_eta_min     |                0.0447 |     -0.0045 |     0.0053 |

The top three features are all about how late the order was, and restaurant rating is also in the list; this makes business
sense because customers ask for refunds when food is late or bad. The value, tenure and distance features rank highly only
because impurity importance favours continuous columns with many split points.

Permutation importance (reporting only; nothing was chosen from it) confirms this: only `delay_ratio`, `delay_min` and
`restaurant_rating` lower the test ROC AUC when shuffled. **`actual_delivery_min` (0.0024 ± 0.0103), `value_per_item`,
`avg_order_value_inr`, `order_value_inr`, `customer_tenure_days`, `delivery_distance_km` and `promised_eta_min` carry no real
signal**: their drop is zero, negative, or smaller than its own standard deviation (`actual_delivery_min` is redundant once
`delay_min` is known).

## 8. Fairness check (champion at `RISK_THRESHOLD = 0.2`, test set, by `city_tier`)

| group   |   test orders |   positives |   predicted risky share |   recall |   precision |
|:--------|--------------:|------------:|------------------------:|---------:|------------:|
| Metro   |           634 |          67 |                  0.4038 |   0.8209 |      0.2148 |
| Tier-2  |           166 |          18 |                  0.5301 |   0.8333 |      0.1705 |

| measure | Metro | Tier-2 | absolute gap | acceptable? |
|---|--:|--:|--:|---|
| Demographic parity (share predicted risky) | 0.4038 | 0.5301 | 0.1263 | Borderline; accepted with monitoring |
| Equalized odds: recall | 0.8209 | 0.8333 | 0.0124 | Yes |
| Equalized odds: precision | 0.2148 | 0.1705 | 0.0444 | Yes (small, within noise for 18 positives) |

Tier-2 orders are flagged more often (53 % vs 40 %). Part of this is real: Tier-2 orders have more delay by design and a
higher true refund rate (13.1 % vs 10.1 % in the EDA). A flag only triggers a proactive check (it does not deny anything),
so we accept the gap but would monitor it. Recall is nearly equal, so refunds are found equally well in both groups.
**Mitigation if the gap were not acceptable:** use a separate threshold per city tier, chosen so both groups have the same
predicted-risky share (or the same precision), or re-weight Tier-2 training rows and re-check.
These gaps are **indicative only**: Tier-2 has only 166 test orders and 18 positives, so one more or one fewer correct
flag moves its recall by about 0.06.

**Other groups (reporting only, same model and threshold).** To cover more than one attribute, `src/train.py` also reports
membership level, weather and customer segment:

| attribute   | group   |   test orders |   positives |   predicted risky share |   recall |   precision |
|:------------|:--------|--------------:|------------:|------------------------:|---------:|------------:|
| membership  | Basic   |           133 |          15 |                  0.391  |   0.6667 |      0.1923 |
| membership  | Gold    |           446 |          43 |                  0.4103 |   0.8605 |      0.2022 |
| membership  | Silver  |           221 |          27 |                  0.4932 |   0.8519 |      0.211  |
| weather     | Clear   |           640 |          61 |                  0.3766 |   0.7541 |      0.1909 |
| weather     | Rain    |           160 |          24 |                  0.6438 |   1      |      0.233  |
| segment     | 0 (new occasional) |           134 |          15 |                  0.4104 |   0.6667 |      0.1818 |
| segment     | 1 (premium) |           138 |          17 |                  0.5217 |   0.9412 |      0.2222 |
| segment     | 2 (loyal regulars) |           528 |          53 |                  0.411  |   0.8302 |      0.2028 |

Precision is similar everywhere (0.18 to 0.23). Rainy-day orders are flagged far more often (64 % vs 38 %), which matches the real
extra delay on rainy days. The one gap to watch is recall for **Basic members / new occasional customers: 0.67 vs about 0.85** for
the others (10 of 15 refunds found). With only 15 positives this is uncertain, but these are the newest customers, the ones a missed
refund is most likely to lose; a per-segment threshold (or more weight on new-customer rows) would be the first mitigation to test.

## 9. Versioning

| version | file | model | test ROC AUC | test F1 (threshold 0.5) |
|---|---|---|--:|--:|
| v1 | `models/model_v1.pkl` | Logistic regression pipeline (best untuned baseline by CV ROC AUC) | 0.7934 | 0.3429 |
| v2 | `models/model_v2.pkl` | Tuned XGBoost (champion by CV average precision) | 0.7985 | 0.4238 |

At `RISK_THRESHOLD = 0.2` the champion's test F1 is 0.3263 (precision 0.2035, recall 0.8235). Details are in
`models/model_registry.md`. `src/predict.py` provides `load_model("v1")` / `load_model("v2")`, `predict_one(order_dict)`
and `predict_batch(input_csv, output_csv)`; the 41 feature columns are stored in `models/feature_meta.json`.
