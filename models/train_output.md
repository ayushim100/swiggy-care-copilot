# Output of `python -m src.train`

## Split
|       |   rows |   no refund (0) |   refund (1) |   refund rate % |
|:------|-------:|----------------:|-------------:|----------------:|
| train |   3200 |            2858 |          342 |         10.6875 |
| test  |    800 |             715 |           85 |         10.625  |

number of model features: 41

## Always-no-refund baseline
accuracy on test: 0.8938

## Logistic regression (threshold 0.5): confusion matrix on test
|                      |   predicted 0 |   predicted 1 |
|:---------------------|--------------:|--------------:|
| actual 0 (no refund) |           713 |             2 |
| actual 1 (refund)    |            67 |            18 |

metrics: {"precision": 0.9, "recall": 0.2118, "f1": 0.3429, "roc_auc": 0.7934}

## Untuned models: test metrics (threshold 0.5) and 5-fold stratified CV on the training part
| model               |   test precision |   test recall |   test f1 |   test roc_auc |   CV ROC AUC mean |   CV ROC AUC std |   train ROC AUC |   train - CV gap |
|:--------------------|-----------------:|--------------:|----------:|---------------:|------------------:|-----------------:|----------------:|-----------------:|
| Logistic regression |           0.9    |        0.2118 |    0.3429 |         0.7934 |            0.7675 |           0.0291 |          0.7931 |           0.0257 |
| Random forest       |           0.8947 |        0.2    |    0.3269 |         0.7202 |            0.7391 |           0.0202 |          1      |           0.2609 |
| XGBoost             |           0.7083 |        0.2    |    0.3119 |         0.7115 |            0.7079 |           0.0127 |          1      |           0.2921 |

### Random forest: confusion matrix on test (threshold 0.5)
|                      |   predicted 0 |   predicted 1 |
|:---------------------|--------------:|--------------:|
| actual 0 (no refund) |           713 |             2 |
| actual 1 (refund)    |            68 |            17 |

### XGBoost: confusion matrix on test (threshold 0.5)
|                      |   predicted 0 |   predicted 1 |
|:---------------------|--------------:|--------------:|
| actual 0 (no refund) |           708 |             7 |
| actual 1 (refund)    |            68 |            17 |

best untuned baseline by CV ROC AUC: Logistic regression

## Tuning (5-fold stratified CV on the training part, scoring = average_precision)
Random forest (GridSearchCV) best_params_: {'class_weight': None, 'max_depth': 4, 'max_features': 0.5, 'min_samples_leaf': 5}
XGBoost (RandomizedSearchCV) best_params_: {'colsample_bytree': 0.6424, 'learning_rate': 0.0174, 'max_depth': 2, 'min_child_weight': 2, 'n_estimators': 229, 'scale_pos_weight': 3, 'subsample': 0.6132}
grid combinations = 36 (x5 folds = 180 fits); randomized n_iter = 30 (x5 folds = 150 fits)

| model                        |   combinations evaluated |   CV average_precision |   CV ROC AUC mean |   CV ROC AUC std |   test precision |   test recall |   test f1 |   test roc_auc |
|:-----------------------------|-------------------------:|-----------------------:|------------------:|-----------------:|-----------------:|--------------:|----------:|---------------:|
| Random forest (GridSearchCV) |                       36 |                 0.4065 |            0.7678 |           0.0284 |           0.9375 |        0.1765 |    0.297  |         0.79   |
| XGBoost (RandomizedSearchCV) |                       30 |                 0.4105 |            0.7751 |           0.0297 |           0.4848 |        0.3765 |    0.4238 |         0.7985 |

champion by cross-validated average_precision: XGBoost (RandomizedSearchCV)

## Decision threshold and cost (champion, test set)
|   threshold |   TN |   FP |   FN |   TP |   precision |   recall |     F1 |   cost FP (INR) |   cost FN (INR) |   total cost (INR) |
|------------:|-----:|-----:|-----:|-----:|------------:|---------:|-------:|----------------:|----------------:|-------------------:|
|         0.2 |  441 |  274 |   15 |   70 |      0.2035 |   0.8235 | 0.3263 |            4110 |            1800 |               5910 |
|         0.3 |  576 |  139 |   35 |   50 |      0.2646 |   0.5882 | 0.365  |            2085 |            4200 |               6285 |
|         0.4 |  642 |   73 |   45 |   40 |      0.354  |   0.4706 | 0.404  |            1095 |            5400 |               6495 |
|         0.5 |  681 |   34 |   53 |   32 |      0.4848 |   0.3765 | 0.4238 |             510 |            6360 |               6870 |

cheapest threshold: 0.2

## L1 vs L2 logistic regression (solver saga, alpha = 10 i.e. C = 0.1, standardised features)
L2: zero coefficients = 0 of 41; test ROC AUC = 0.7939
L1: zero coefficients = 26 of 41; test ROC AUC = 0.7989
features removed by L1 (coefficient exactly 0): ['order_value_inr', 'delivery_distance_km', 'promised_eta_min', 'actual_delivery_min', 'customer_age', 'customer_tenure_days', 'is_high_value_order', 'order_month', 'order_dayofweek', 'is_weekend', 'delay_ratio', 'value_per_item', 'membership_level_code', 'city_tier_Metro', 'city_tier_Tier-2', 'cuisine_category_North Indian', 'cuisine_category_South Indian', 'payment_mode_Card', 'payment_mode_Cash on Delivery', 'payment_mode_Wallet', 'weather_Clear', 'weather_Rain', 'distance_band_2-4 km', 'distance_band_4-6 km', 'segment_0', 'segment_2']

|                               |   L2 coef |   L1 coef |
|:------------------------------|----------:|----------:|
| delay_min                     |    0.6004 |    1.0246 |
| restaurant_rating             |   -0.4509 |   -0.4179 |
| actual_delivery_min           |    0.4373 |    0      |
| orders_last_90d               |   -0.1907 |   -0.0688 |
| distance_band_9-14 km         |    0.1655 |    0.1518 |
| items_count                   |    0.1545 |    0.1206 |
| promised_eta_min              |   -0.1259 |    0      |
| payment_mode_UPI              |   -0.1022 |   -0.1295 |
| delay_ratio                   |    0.0961 |    0      |
| segment_0                     |   -0.0898 |    0      |
| delivery_distance_km          |   -0.0879 |    0      |
| distance_band_6-9 km          |   -0.076  |   -0.0237 |
| customer_tenure_days          |   -0.0749 |    0      |
| avg_order_value_inr           |    0.0694 |    0.0203 |
| distance_band_0-2 km          |    0.0651 |    0.0645 |
| order_value_inr               |   -0.0643 |    0      |
| cuisine_category_Fast Food    |    0.0587 |    0.0314 |
| cuisine_category_Biryani      |   -0.0575 |   -0.0178 |
| payment_mode_Card             |    0.0554 |    0      |
| order_hour                    |    0.0544 |    0.0172 |
| payment_mode_Cash on Delivery |    0.0539 |    0      |
| is_high_value_order           |   -0.0527 |    0      |
| is_weekend                    |   -0.0511 |    0      |
| segment_2                     |    0.0493 |    0      |
| cuisine_category_Chinese      |    0.0487 |    0.0132 |
| distance_band_2-4 km          |   -0.0475 |    0      |
| cuisine_category_Desserts     |   -0.0447 |   -0.006  |
| order_month                   |    0.036  |    0      |
| membership_level_code         |    0.0358 |    0      |
| cuisine_category_South Indian |   -0.033  |    0      |
| order_dayofweek               |    0.0306 |    0      |
| payment_mode_Wallet           |    0.0301 |    0      |
| segment_1                     |    0.0262 |    0.0011 |
| distance_band_4-6 km          |   -0.0204 |    0      |
| customer_age                  |    0.016  |    0      |
| cuisine_category_North Indian |    0.0156 |    0      |
| value_per_item                |   -0.0113 |    0      |
| weather_Rain                  |   -0.0076 |    0      |
| weather_Clear                 |    0.0076 |    0      |
| city_tier_Tier-2              |   -0.0074 |    0      |
| city_tier_Metro               |    0.0074 |    0      |

## Random forest (untuned, 300 trees) out-of-bag score (accuracy): 0.9038
tuned random forest out-of-bag score (accuracy): 0.9034
## Top-10 impurity importance and test-set permutation importance (scoring = roc_auc)
|                      |   impurity importance |   perm mean |   perm std |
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

## Fairness by city_tier (champion at threshold 0.2)
| group   |   test orders |   positives |   predicted risky share |   recall |   precision |
|:--------|--------------:|------------:|------------------------:|---------:|------------:|
| Metro   |           634 |          67 |                  0.4038 |   0.8209 |      0.2148 |
| Tier-2  |           166 |          18 |                  0.5301 |   0.8333 |      0.1705 |

absolute gaps: {"predicted risky share": 0.1263, "recall": 0.0124, "precision": 0.0444}

## Fairness by other groups (champion at threshold 0.2, reporting only)
| attribute   | group   |   test orders |   positives |   predicted risky share |   recall |   precision |
|:------------|:--------|--------------:|------------:|------------------------:|---------:|------------:|
| membership  | Basic   |           133 |          15 |                  0.391  |   0.6667 |      0.1923 |
| membership  | Gold    |           446 |          43 |                  0.4103 |   0.8605 |      0.2022 |
| membership  | Silver  |           221 |          27 |                  0.4932 |   0.8519 |      0.211  |
| weather     | Clear   |           640 |          61 |                  0.3766 |   0.7541 |      0.1909 |
| weather     | Rain    |           160 |          24 |                  0.6438 |   1      |      0.233  |
| segment     | 0       |           134 |          15 |                  0.4104 |   0.6667 |      0.1818 |
| segment     | 1       |           138 |          17 |                  0.5217 |   0.9412 |      0.2222 |
| segment     | 2       |           528 |          53 |                  0.411  |   0.8302 |      0.2028 |

## Saved models
{
 "date": "2026-12-11",
 "risk_threshold": 0.2,
 "v1": {
  "name": "Logistic regression",
  "precision": 0.9,
  "recall": 0.21176470588235294,
  "f1": 0.34285714285714286,
  "roc_auc": 0.7934183463595229,
  "params": "{'C': 'deprecated', 'alpha': 1.0, 'class_weight': None, 'dual': 'deprecated', 'fit_intercept': True, 'intercept_scaling': 'deprecated', 'l1_ratio': 0.0, 'max_iter': 5000, 'random_state': 42, 'solver': 'auto', 'tol': 0.0001, 'verbose': 0, 'warm_start': False}"
 },
 "v2": {
  "name": "XGBoost (RandomizedSearchCV)",
  "precision": 0.48484848484848486,
  "recall": 0.3764705882352941,
  "f1": 0.423841059602649,
  "roc_auc": 0.7984862196626902,
  "f1_at_threshold": 0.32634032634032634,
  "precision_at_threshold": 0.20348837209302326,
  "recall_at_threshold": 0.8235294117647058,
  "params": {
   "colsample_bytree": 0.6424,
   "learning_rate": 0.0174,
   "max_depth": 2,
   "min_child_weight": 2,
   "n_estimators": 229,
   "scale_pos_weight": 3,
   "subsample": 0.6132
  }
 }
}
