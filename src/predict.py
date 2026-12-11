"""Parts B and F: model loading, the model matrix, and single / batch refund-risk prediction.

predict_one(order_dict)            -> risk probability for one cleaned order (real time)
predict_batch(input_csv, out_csv)  -> probabilities and flags for a whole file (batch)
"""
import json
import os
import time

import joblib
import numpy as np
import pandas as pd

from src.features import DISTANCE_LABELS, build_features

MODELS_DIR = "models"
MODEL_FILES = {"v1": os.path.join(MODELS_DIR, "model_v1.pkl"), "v2": os.path.join(MODELS_DIR, "model_v2.pkl")}
FEATURE_META = os.path.join(MODELS_DIR, "feature_meta.json")
CUSTOMER_SEGMENTS = os.path.join("data", "processed", "customer_segments.csv")
N_SEGMENTS = 3
DEFAULT_VERSION = "v2"

# Cheapest threshold in the Part B cost table (FP = INR 15, FN = INR 120), see docs/modelling_report.md
RISK_THRESHOLD = 0.2

# Upper IQR fence of order_value_inr on the cleaned data (Part A); used to flag single new orders
HIGH_VALUE_UPPER_FENCE_INR = 705.0

DROP_COLS = ["order_id", "customer_id", "refund_requested", "distance_band", "segment"]

_cache = {}


def model_matrix(feats):
    """Turn the feature table (with a segment column) into the numeric model matrix.

    distance_band and segment are one-hot encoded with fixed categories so one order and the full
    table always get identical columns.
    """
    X = feats.drop(columns=[c for c in DROP_COLS if c in feats.columns]).copy()
    for lab in DISTANCE_LABELS:
        X[f"distance_band_{lab}"] = (feats["distance_band"] == lab).astype(int)
    for s in range(N_SEGMENTS):
        X[f"segment_{s}"] = (feats["segment"].astype(int) == s).astype(int)
    return X.astype(float)


def load_model(version=DEFAULT_VERSION):
    """Load models/model_v1.pkl or models/model_v2.pkl (cached after the first call)."""
    if version not in MODEL_FILES:
        raise ValueError(f"unknown model version {version!r}; use one of {list(MODEL_FILES)}")
    if version not in _cache:
        _cache[version] = joblib.load(MODEL_FILES[version])
    return _cache[version]


def _feature_columns():
    if "meta" not in _cache:
        with open(FEATURE_META, encoding="utf-8") as f:
            _cache["meta"] = json.load(f)
    return _cache["meta"]["feature_columns"]


def _segment_lookup():
    if "segments" not in _cache:
        seg = pd.read_csv(CUSTOMER_SEGMENTS)
        _cache["segments"] = dict(zip(seg["customer_id"], seg["segment"]))
    return _cache["segments"]


def _prepare(clean_df):
    """Cleaned orders -> model matrix in the exact training column order."""
    df = clean_df.copy()
    if "is_high_value_order" not in df.columns:
        df["is_high_value_order"] = df["order_value_inr"] > HIGH_VALUE_UPPER_FENCE_INR
    feats = build_features(df)
    lookup = _segment_lookup()
    seg = feats["customer_id"].map(lookup)
    if seg.isna().any():                      # unseen customer: assign with the saved K-Means
        from src.segments import assign_segment
        for i in np.where(seg.isna())[0]:
            seg.iloc[i] = assign_segment(df.iloc[i])
    feats["segment"] = seg.astype(int)
    return model_matrix(feats)[_feature_columns()]


def predict_one(order_dict, version=DEFAULT_VERSION):
    """Return the refund-risk probability (float) for one cleaned order given as a dict.

    The dict holds the cleaned-order columns except refund_requested, including customer_id.
    """
    X = _prepare(pd.DataFrame([order_dict]))
    return float(load_model(version).predict_proba(X)[0, 1])


def predict_batch(input_csv, output_csv, version=DEFAULT_VERSION):
    """Score every order in input_csv (cleaned-order columns) and write order_id, probability and flag.

    Returns a DataFrame with order_id, risk_probability and is_risky (the probabilities in memory,
    before any CSV rounding).
    """
    df = pd.read_csv(input_csv)
    proba = load_model(version).predict_proba(_prepare(df))[:, 1]
    out = pd.DataFrame({"order_id": df["order_id"], "risk_probability": proba,
                        "is_risky": proba >= RISK_THRESHOLD})
    out.to_csv(output_csv, index=False)
    return out


if __name__ == "__main__":
    clean = pd.read_csv(os.path.join("data", "processed", "orders_clean.csv"))
    rows = clean.drop(columns=["refund_requested"]).to_dict("records")
    load_model(); _prepare(clean.head(1))                 # warm caches before timing
    t0 = time.perf_counter()
    singles = [predict_one(r) for r in rows[:100]]
    t_one = (time.perf_counter() - t0) / 100
    t0 = time.perf_counter()
    batch = predict_batch(os.path.join("data", "processed", "orders_clean.csv"),
                          os.path.join("data", "processed", "risk_scores.csv"))
    t_batch = time.perf_counter() - t0
    diff = np.max(np.abs(np.array(singles[:20]) - batch["risk_probability"].to_numpy()[:20]))
    print(f"predict_one average over 100 calls: {t_one * 1000:.3f} ms per order")
    print(f"predict_batch over {len(batch)} orders: {t_batch * 1000:.1f} ms total, "
          f"{t_batch / len(batch) * 1000:.4f} ms per order")
    print(f"max |predict_one - predict_batch| over 20 orders: {diff:.3e}")
    reread = pd.read_csv(os.path.join("data", "processed", "risk_scores.csv"))["risk_probability"].to_numpy()
    print(f"max |predict_one - re-read CSV| over 20 orders: {np.max(np.abs(np.array(singles[:20]) - reread[:20])):.3e}")
    print("risky orders at threshold", RISK_THRESHOLD, ":", int(batch["is_risky"].sum()))
