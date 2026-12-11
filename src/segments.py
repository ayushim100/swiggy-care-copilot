"""Part B task 1: customer segments with K-Means.

Run from the repository root:  python -m src.segments
Reads data/processed/orders_features.csv, writes data/processed/customer_segments.csv,
data/processed/orders_model.csv and models/segmenter.pkl.
"""
import os
import sys

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.data import PROCESSED_DIR
from src.features import ORDERS_FEATURES

SEG_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
CUSTOMER_SEGMENTS = os.path.join(PROCESSED_DIR, "customer_segments.csv")
ORDERS_MODEL = os.path.join(PROCESSED_DIR, "orders_model.csv")
SEGMENTER = os.path.join("models", "segmenter.pkl")
FINAL_K = 3
RANDOM_STATE = 42


def customer_table(orders):
    """One row per customer_id with the three customer-level columns (constant within a customer)."""
    return orders.groupby("customer_id", as_index=False)[SEG_COLS].first()


def k_scan(X, ks=range(2, 7)):
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(X)
        rows.append({"K": k, "inertia": round(km.inertia_, 2),
                     "silhouette": round(silhouette_score(X, km.labels_), 4)})
    return pd.DataFrame(rows)


def fit_segmenter(cust, k=FINAL_K):
    scaler = StandardScaler().fit(cust[SEG_COLS])
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(scaler.transform(cust[SEG_COLS]))
    return scaler, km


def assign_segment(customer_row, segmenter=None):
    """Assign a segment to one customer from its three columns using the saved scaler and K-Means."""
    seg = segmenter or joblib.load(SEGMENTER)
    X = pd.DataFrame([{c: customer_row[c] for c in SEG_COLS}])
    raw = int(seg["kmeans"].predict(seg["scaler"].transform(X))[0])
    return int(seg["label_map"][raw])


if __name__ == "__main__":
    orders = pd.read_csv(ORDERS_FEATURES)
    cust = customer_table(orders)
    print("customers:", len(cust))
    X = StandardScaler().fit_transform(cust[SEG_COLS])
    print(k_scan(X).to_markdown(index=False))
    if "--scan-only" in sys.argv:
        sys.exit()

    scaler, km = fit_segmenter(cust)
    cust["segment"] = km.labels_
    # stable labels: order the segments by mean orders_last_90d (0 = lowest)
    order = cust.groupby("segment")["orders_last_90d"].mean().sort_values().index
    remap = {old: new for new, old in enumerate(order)}
    cust["segment"] = cust["segment"].map(remap)
    model = orders.merge(cust[["customer_id", "segment"]], on="customer_id", how="left")
    assert model["segment"].notna().all() and len(model) == len(orders)

    prof = cust.groupby("segment").agg(customers=("customer_id", "count"),
                                       **{f"mean_{c}": (c, "mean") for c in SEG_COLS}).round(1)
    prof["orders"] = model.groupby("segment").size()
    prof["refund_rate_pct"] = (model.groupby("segment")["refund_requested"].mean() * 100).round(2)
    print(prof.to_markdown())

    cust[["customer_id", "segment"]].to_csv(CUSTOMER_SEGMENTS, index=False)
    model.to_csv(ORDERS_MODEL, index=False)
    os.makedirs("models", exist_ok=True)
    joblib.dump({"scaler": scaler, "kmeans": km, "label_map": remap, "columns": SEG_COLS}, SEGMENTER)
    print("wrote", CUSTOMER_SEGMENTS, ORDERS_MODEL, SEGMENTER)
