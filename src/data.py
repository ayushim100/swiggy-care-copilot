"""Part A: reading, auditing and cleaning the raw order and ticket data.

Run from the repository root:  python -m src.data
It prints the audit of the raw orders and writes data/processed/orders_clean.csv.
"""
import os

import numpy as np
import pandas as pd

RAW_DIR = os.path.join("data", "raw")
PROCESSED_DIR = os.path.join("data", "processed")
ORDERS_RAW = os.path.join(RAW_DIR, "orders.csv")
TICKETS_RAW = os.path.join(RAW_DIR, "tickets.csv")
ORDERS_CLEAN = os.path.join(PROCESSED_DIR, "orders_clean.csv")

DATE_FORMAT = "%d-%m-%Y"


def read_orders(path=ORDERS_RAW):
    """Read the orders CSV and return it as a DataFrame (no cleaning)."""
    return pd.read_csv(path)


def read_tickets(path=TICKETS_RAW):
    """Read the tickets CSV and return it as a DataFrame (no cleaning)."""
    return pd.read_csv(path)


def audit_orders(df):
    """Return a dictionary describing the raw orders table.

    Keys: shape, dtypes (Series), missing (Series), n_duplicates (int),
    describe (DataFrame of df.describe() over numeric columns).
    """
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "n_duplicates": int(df.duplicated().sum()),
        "describe": df.describe(),
    }


def iqr_fences(s):
    """Return (q1, q3, iqr, lower_fence, upper_fence) for a numeric Series using the 1.5 x IQR rule."""
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return q1, q3, iqr, q1 - 1.5 * iqr, q3 + 1.5 * iqr


def clean_orders(df):
    """Clean the raw orders and return a new DataFrame.

    Steps:
    1. drop exact duplicate rows (keep the first occurrence);
    2. parse order_date with the explicit format DD-MM-YYYY;
    3. fill missing restaurant_rating and customer_age with the median of the de-duplicated column;
    4. add is_high_value_order, True when order_value_inr is above the IQR upper fence
       (or below the lower fence); outliers are flagged, never deleted.
    """
    out = df.drop_duplicates(keep="first").reset_index(drop=True).copy()
    out["order_date"] = pd.to_datetime(out["order_date"], format=DATE_FORMAT)
    for col in ["restaurant_rating", "customer_age"]:
        out[col] = out[col].fillna(out[col].median())
    _, _, _, lo, hi = iqr_fences(out["order_value_inr"])
    out["is_high_value_order"] = (out["order_value_inr"] > hi) | (out["order_value_inr"] < lo)
    assert len(out) == out["order_id"].nunique(), "duplicate order_id after cleaning"
    assert out.isna().sum().sum() == 0, "missing values after cleaning"
    return out


def _md(df):
    return df.to_markdown() if hasattr(df, "to_markdown") else df.to_string()


if __name__ == "__main__":
    raw = read_orders()
    a = audit_orders(raw)
    print("shape:", a["shape"])
    print("duplicated rows:", a["n_duplicates"])
    print(pd.DataFrame({"dtype": a["dtypes"], "missing": a["missing"]}).to_markdown())
    print(a["describe"].round(3).T.to_markdown())
    clean = clean_orders(raw)
    dedup = raw.drop_duplicates()
    print("median restaurant_rating:", dedup.restaurant_rating.median(),
          "median customer_age:", dedup.customer_age.median())
    q1, q3, iqr, lo, hi = iqr_fences(clean["order_value_inr"])
    print(f"order_value_inr Q1={q1} Q3={q3} IQR={iqr} lower={lo} upper={hi}")
    print("is_high_value_order:", int(clean.is_high_value_order.sum()))
    print("clean shape:", clean.shape, "missing:", int(clean.isna().sum().sum()),
          "unique order_id:", clean.order_id.nunique())
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    clean.to_csv(ORDERS_CLEAN, index=False)
    print("wrote", ORDERS_CLEAN)
