"""Part A: feature engineering on the cleaned orders.

Run from the repository root:  python -m src.features
Reads data/processed/orders_clean.csv and writes data/processed/orders_features.csv.

No scaling happens here: scalers are fitted inside modelling on the training split only.
Category lists are fixed below so a single order (Part B predict_one, Part F API) gets
exactly the same one-hot columns as the full table.
"""
import os

import pandas as pd

from src.data import ORDERS_CLEAN, PROCESSED_DIR

ORDERS_FEATURES = os.path.join(PROCESSED_DIR, "orders_features.csv")

DISTANCE_EDGES = [0, 2, 4, 6, 9, 14]
DISTANCE_LABELS = ["0-2 km", "2-4 km", "4-6 km", "6-9 km", "9-14 km"]
MEMBERSHIP_ORDER = {"Basic": 0, "Silver": 1, "Gold": 2}
ONE_HOT_CATEGORIES = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": ["Biryani", "Chinese", "Desserts", "Fast Food", "North Indian", "South Indian"],
    "payment_mode": ["Card", "Cash on Delivery", "UPI", "Wallet"],
    "weather": ["Clear", "Rain"],
}
NUMERIC_PASSTHROUGH = ["order_hour", "items_count", "order_value_inr", "delivery_distance_km",
                       "promised_eta_min", "actual_delivery_min", "restaurant_rating", "customer_age",
                       "customer_tenure_days", "orders_last_90d", "avg_order_value_inr"]
ID_COLS = ["order_id", "customer_id"]
TARGET = "refund_requested"


def build_features(df):
    """Return a new feature DataFrame built from cleaned orders (one row per input row).

    Columns: order_id, customer_id, the numeric pass-through columns, is_high_value_order,
    order_month, order_dayofweek, is_weekend, delay_min, delay_ratio, value_per_item,
    distance_band, membership_level_code, one-hot columns for city_tier, cuisine_category,
    payment_mode and weather, and refund_requested when present in the input.
    """
    src = df.copy()
    # cleaned order_date is a datetime in memory and ISO text (YYYY-MM-DD) once saved to CSV
    date = pd.to_datetime(src["order_date"], format="ISO8601")
    out = src[ID_COLS + NUMERIC_PASSTHROUGH].copy()
    if "is_high_value_order" in src:
        out["is_high_value_order"] = src["is_high_value_order"].astype(bool).astype(int)
    out["order_month"] = date.dt.month
    out["order_dayofweek"] = date.dt.day_of_week         # Monday = 0 ... Sunday = 6
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)
    out["delay_min"] = src["actual_delivery_min"] - src["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / src["promised_eta_min"]
    out["value_per_item"] = src["order_value_inr"] / src["items_count"]
    # the data never exceeds 14 km (the generator clips it), but a new single order might: clip only for
    # banding so such an order falls in the last band instead of getting no band at all
    banded_km = src["delivery_distance_km"].clip(lower=DISTANCE_EDGES[0], upper=DISTANCE_EDGES[-1])
    out["distance_band"] = pd.cut(banded_km, bins=DISTANCE_EDGES,
                                  labels=DISTANCE_LABELS, include_lowest=True).astype(str)
    out["membership_level_code"] = src["membership_level"].map(MEMBERSHIP_ORDER).astype(int)
    for col, cats in ONE_HOT_CATEGORIES.items():
        for cat in cats:
            out[f"{col}_{cat}"] = (src[col] == cat).astype(int)
    if TARGET in src:
        out[TARGET] = src[TARGET].astype(int)
    return out


if __name__ == "__main__":
    clean = pd.read_csv(ORDERS_CLEAN)
    feats = build_features(clean)
    print("shape:", feats.shape)
    print("columns:", list(feats.columns))
    print("distance_band counts:\n", feats["distance_band"].value_counts().sort_index().to_markdown())
    print("missing distance_band:", int((feats["distance_band"] == "nan").sum() + feats["distance_band"].isna().sum()))
    print("membership check:\n", pd.crosstab(clean["membership_level"], feats["membership_level_code"]).to_markdown())
    feats.to_csv(ORDERS_FEATURES, index=False)
    print("wrote", ORDERS_FEATURES)
