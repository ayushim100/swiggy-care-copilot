"""Part A: exploratory numbers for docs/eda_findings.md.

Run from the repository root:  python -m src.eda
Uses the de-duplicated raw orders (4,000 unique orders, missing values left as they are)
so the statistics describe the real data, not the imputed values.
"""
import pandas as pd

from src.data import iqr_fences, read_orders

FOUR = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]


def five_number_summary(df, cols=FOUR):
    rows = {}
    for c in cols:
        s = df[c].dropna()
        rows[c] = {"min": s.min(), "Q1": s.quantile(0.25), "median": s.median(),
                   "Q3": s.quantile(0.75), "max": s.max(), "skew": round(s.skew(), 3)}
    return pd.DataFrame(rows).T


def iqr_outliers(df, cols=FOUR):
    rows = {}
    for c in cols:
        s = df[c].dropna()
        q1, q3, iqr, lo, hi = iqr_fences(s)
        rows[c] = {"Q1": q1, "Q3": q3, "IQR": iqr, "lower_fence": lo, "upper_fence": hi,
                   "below": int((s < lo).sum()), "above": int((s > hi).sum()),
                   "outliers": int(((s < lo) | (s > hi)).sum())}
    return pd.DataFrame(rows).T


def target_correlations(df, target="refund_requested"):
    num = df.select_dtypes("number")
    corr = num.corr()[target].drop(target)
    return corr.reindex(corr.abs().sort_values(ascending=False).index).round(4).to_frame("corr_with_refund")


def refund_rate_by(df, col, target="refund_requested"):
    g = df.groupby(col)[target].agg(orders="count", refunds="sum", refund_rate_pct="mean")
    g["refund_rate_pct"] = (g["refund_rate_pct"] * 100).round(2)
    return g


if __name__ == "__main__":
    df = read_orders().drop_duplicates()
    print("rows:", len(df))
    print("\n(a) five-number summary\n", five_number_summary(df).to_markdown())
    print("\n(b) IQR outliers\n", iqr_outliers(df).to_markdown())
    print("\n(c) correlation with refund_requested\n", target_correlations(df).to_markdown())
    print("\noverall refund rate %:", round(df.refund_requested.mean() * 100, 3))
    for c in ["city_tier", "payment_mode", "weather"]:
        print(f"\n(d) refund rate by {c}\n", refund_rate_by(df, c).to_markdown())
