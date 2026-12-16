# Data audit (Part A)

All numbers come from `python -m src.data` (function `audit_orders` in `src/data.py`) on the committed
`data/raw/orders.csv`. Environment: Python 3.13.13, NumPy 2.5.5, pandas 3.1.2. The generator output matches
the reference table in the brief exactly (4,080 rows, 80 duplicates, 169 / 195 missing cells, 427 refunds).

## 1. Raw shape and duplicates

| Item | Value |
|---|---|
| Raw shape (rows, columns) | (4080, 21) |
| Fully duplicated rows | 80 |
| Unique orders after removing duplicates | 4,000 |
| Distinct customers | 1,048 |
| Orders with `refund_requested = 1` (unique orders) | 427 (10.675 %) |

## 2. Data types and missing values per column (raw file)

|                      | dtype   |   missing |
|:---------------------|:--------|----------:|
| order_id             | str     |         0 |
| customer_id          | str     |         0 |
| order_date           | str     |         0 |
| order_hour           | int64   |         0 |
| city                 | str     |         0 |
| city_tier            | str     |         0 |
| cuisine_category     | str     |         0 |
| membership_level     | str     |         0 |
| payment_mode         | str     |         0 |
| weather              | str     |         0 |
| items_count          | int64   |         0 |
| order_value_inr      | int64   |         0 |
| delivery_distance_km | float64 |         0 |
| promised_eta_min     | int64   |         0 |
| actual_delivery_min  | int64   |         0 |
| restaurant_rating    | float64 |       169 |
| customer_age         | float64 |       195 |
| customer_tenure_days | int64   |         0 |
| orders_last_90d      | int64   |         0 |
| avg_order_value_inr  | int64   |         0 |
| refund_requested     | int64   |         0 |

After removing the 80 duplicates, `restaurant_rating` has 165 missing cells and `customer_age` has 189.
`order_date` is text in `DD-MM-YYYY` form in the raw file.

## 3. `df.describe()` for the numeric columns (raw file, 4,080 rows)

|                      |   count |    mean |     std |   min |    25% |   50% |   75% |   max |
|:---------------------|--------:|--------:|--------:|------:|-------:|------:|------:|------:|
| order_hour           |    4080 |  17.283 |   3.78  |  10   |  14    |  18   |  20   |    23 |
| items_count          |    4080 |   3.589 |   1.584 |   1   |   2    |   3   |   5   |     9 |
| order_value_inr      |    4080 | 397.344 | 370.4   |  95   | 244.75 | 312   | 430   |  8874 |
| delivery_distance_km |    4080 |   4.132 |   2.369 |   0.4 |   2.4  |   3.7 |   5.4 |    14 |
| promised_eta_min     |    4080 |  36.512 |   9.917 |  15   |  29    |  35   |  42   |    80 |
| actual_delivery_min  |    4080 |  50.958 |  18.84  |  13   |  39    |  49   |  59   |   290 |
| restaurant_rating    |    3911 |   4.084 |   0.492 |   2.5 |   3.7  |   4.1 |   4.4 |     5 |
| customer_age         |    3885 |  40.798 |  13.889 |  18   |  28    |  41   |  53   |    65 |
| customer_tenure_days |    4080 | 557.574 | 293.422 |   3   | 417.75 | 588   | 755   |  1309 |
| orders_last_90d      |    4080 |  10.913 |   5.775 |   1   |   5    |  13   |  15   |    22 |
| avg_order_value_inr  |    4080 | 370.72  | 184.174 | 156   | 262    | 298.5 | 355   |   963 |
| refund_requested     |    4080 |   0.107 |   0.309 |   0   |   0    |   0   |   0   |     1 |

## 4. Cleaning choices (`clean_orders` in `src/data.py`)

Output: `data/processed/orders_clean.csv`, shape (4000, 22), 0 missing cells, 4,000 unique `order_id`.

1. **Duplicates.** The 80 exact duplicate rows are removed with `drop_duplicates(keep="first")`. They are copies
   of real orders (same `order_id` and every other field), so keeping them would double-count those orders in
   every statistic and leak identical rows across the train/test split in Part B.
2. **Dates.** `order_date` is parsed with the explicit format `%d-%m-%Y`. An explicit format avoids pandas guessing
   month-first for dates such as `03-04-2026`, which would silently swap day and month.
3. **`restaurant_rating` missing (165 cells) → median 4.1.** Ratings are bounded (2.5 to 5.0) and clipped at both ends,
   so the median is robust and is itself a real, valid rating value; it equals the typical restaurant (the mean is
   4.08, nearly the same). Using the median avoids inventing an extreme rating that could push the refund model.
4. **`customer_age` missing (189 cells) → median 41.0.** Age is roughly uniform from 18 to 65, so mean and median almost
   coincide; the median is chosen because it is robust and stays a whole number of years. Age carries almost no
   signal for refunds (correlation −0.007), so a simple central value is enough.
5. **Outliers in `order_value_inr` are flagged, not deleted.** The IQR rule on the de-duplicated values gives
   Q1 = 245, Q3 = 429, IQR = 184, lower fence = −31, upper fence = 705 INR. The new boolean column
   `is_high_value_order` marks **410** orders (all above the upper fence; none below). This is far more than the 8 injected
   extreme values (4,500 to 8,874 INR), because the "premium" customer group genuinely orders around 750 INR on
   average. Deleting them would be wrong here: these are real, valid orders from a real customer group, removing
   them would drop about 10 % of the data and bias the refund model against premium customers, and the model
   (and the care team) must still score them in production. Flagging keeps the information and lets models use it.

## 5. Feature engineering choices (`build_features` in `src/features.py`)

Output: `data/processed/orders_features.csv`, shape (4000, 37).

- **Date-time features:** `order_month`, `order_dayofweek` (Monday = 0), `is_weekend` (Saturday or Sunday).
- **Derived features:** `delay_min = actual_delivery_min − promised_eta_min`, `delay_ratio = delay_min / promised_eta_min`,
  `value_per_item = order_value_inr / items_count`.
- **`distance_band` bin edges:** `[0, 2, 4, 6, 9, 14]` km with labels `0-2 km`, `2-4 km`, `4-6 km`, `6-9 km`, `9-14 km` (distances above 14 km, which the data never has but a new single order could, are clipped to 14 for banding and fall in `9-14 km`)
  (`include_lowest=True`, right-closed bins). The data range is 0.4 to 14.0 km, so every row lands in a band; counts are
  758, 1,471, 1,021, 591 and 159, with 0 missing.
- **`membership_level_code`:** explicit mapping `Basic → 0`, `Silver → 1`, `Gold → 2` (checked by cross-tab: 677 Basic = 0,
  1,107 Silver = 1, 2,216 Gold = 2). An alphabetical integer encoding would give Basic = 0, Gold = 1, Silver = 2, which tells a
  model that Silver is "more" than Gold and that Gold sits between the other two. That breaks the real ordering of
  the tiers, so any model using the number as a magnitude (logistic regression, distance-based methods) would learn a wrong pattern.
- **One-hot columns** for `city_tier`, `cuisine_category`, `payment_mode` and `weather` use fixed category lists defined in
  `src/features.py`, so a single new order gets exactly the same columns as the full table.
- **Kept columns:** `order_id`, `customer_id` (for joins) and `refund_requested` (the target).
- **No scaling here.** Scaling statistics (mean, standard deviation) must be learned only from the training rows; if we
  scaled in Part A over all 4,000 orders, the test rows would leak into the scaler and the test score would look better
  than what we would see on truly new orders. So the scaler is fitted inside the Part B pipeline on the training split only.
- **Known simplification.** The cleaning statistics (the medians used for imputation and the IQR fence of 705 INR) and the
  customer segmentation in Part B are computed on all rows by design, before the train/test split. This leaks a
  very small amount of test information into those steps; it is accepted to keep one cleaned table for the whole
  project, and is named here as a known simplification.
