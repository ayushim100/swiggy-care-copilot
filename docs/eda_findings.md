# EDA findings (Part A)

All numbers come from `python -m src.eda` on the 4,000 unique orders (raw file with the 80 exact duplicates removed;
missing values are left out, not imputed, so the statistics describe the real data).

## (a) Five-number summary

| Column               |   min |    Q1 |   median |    Q3 |   max |   skewness |
|:---------------------|------:|------:|---------:|------:|------:|-------:|
| order_value_inr      |  95   | 245   |    311   | 429   |  8874 | 12.594 |
| delivery_distance_km |   0.4 |   2.4 |      3.7 |   5.4 |    14 |  1.065 |
| actual_delivery_min  |  13   |  39   |     49   |  59   |   290 |  2.599 |
| restaurant_rating    |   2.5 |   3.7 |      4.1 |   4.4 |     5 | -0.137 |

**Most skewed: `order_value_inr`** (skewness 12.6). Its median is 311 INR and Q3 is 429 INR, but the maximum is 8,874 INR
because of the eight injected extreme orders (4,500 to 9,000 INR) plus the premium customer group, so a long right tail pulls
the mean far above the median.

## (b) Outliers by the 1.5 × IQR rule

Lower fence = Q1 − 1.5 × IQR, upper fence = Q3 + 1.5 × IQR.

| Column               |    Q1 |    Q3 |   IQR |   lower fence |   upper fence |   below |   above |   outliers |
|:---------------------|------:|------:|------:|--------------:|--------------:|--------:|--------:|-----------:|
| order_value_inr      | 245   | 429   | 184   |        -31    |        705    |       0 |     410 |        410 |
| delivery_distance_km |   2.4 |   5.4 |   3   |         -2.1  |          9.9  |       0 |     105 |        105 |
| actual_delivery_min  |  39   |  59   |  20   |          9    |         89    |       0 |     105 |        105 |
| restaurant_rating    |   3.7 |   4.4 |   0.7 |          2.65 |          5.45 |      12 |       0 |         12 |

The 410 high order values are mostly real premium-customer orders, not errors; they are flagged in `is_high_value_order`
rather than deleted (see `docs/data_audit.md`). The 12 rating outliers are very low ratings near the 2.5 floor (7 orders at 2.5 and 5 at 2.6).

## (c) Correlation of each numeric column with `refund_requested` (sorted by absolute value)

| Column               |   correlation |
|:---------------------|-------------------:|
| actual_delivery_min  |             0.3323 |
| restaurant_rating    |            -0.1226 |
| order_hour           |             0.0784 |
| items_count          |             0.0503 |
| avg_order_value_inr  |             0.0366 |
| orders_last_90d      |            -0.0364 |
| customer_tenure_days |            -0.0175 |
| delivery_distance_km |             0.0161 |
| promised_eta_min     |             0.0143 |
| customer_age         |            -0.0074 |
| order_value_inr      |             0.0032 |

Late delivery is by far the strongest single signal (0.33), followed by a lower restaurant rating (−0.12). The order hour
matters slightly because the 19:00 to 22:00 peak adds delay. Order value, age and distance carry almost no linear signal.

## (d) Refund rate by group (group-by aggregation)

Overall refund rate: **10.675 %** (427 of 4,000).

**By `city_tier`**

| city_tier   |   orders |   refunds |   refund rate % |
|:------------|---------:|----------:|------------------:|
| Metro       |     3183 |       320 |             10.05 |
| Tier-2      |      817 |       107 |             13.1  |

**By `payment_mode`**

| payment_mode     |   orders |   refunds |   refund rate % |
|:-----------------|---------:|----------:|------------------:|
| Card             |      743 |        80 |             10.77 |
| Cash on Delivery |      694 |        84 |             12.1  |
| UPI              |     2157 |       217 |             10.06 |
| Wallet           |      406 |        46 |             11.33 |

**By `weather`**

| weather   |   orders |   refunds |   refund rate % |
|:----------|---------:|----------:|------------------:|
| Clear     |     3230 |       314 |              9.72 |
| Rain      |      770 |       113 |             14.68 |

Rain (14.7 % vs 9.7 %) and Tier-2 cities (13.1 % vs 10.1 %) both raise the refund rate, which fits the data: both add
delivery delay, and delay drives refunds. Payment mode differences are small (10.1 % to 12.1 %).
