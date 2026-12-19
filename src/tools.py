"""Part E: the four agent tools. Each is a plain function that returns a dictionary and never raises on bad input."""
import os
import re

import pandas as pd

ORDERS_CLEAN = os.path.join("data", "processed", "orders_clean.csv")
ORDER_ID_RE = re.compile(r"^ORD\d{6}$")
P01_TIERS_INR = [(60, 100), (30, 50)]        # (minimum delay in minutes, credit in INR), checked in this order

_cache = {}


def _orders():
    if "orders" not in _cache:
        _cache["orders"] = pd.read_csv(ORDERS_CLEAN).set_index("order_id", drop=False)
    return _cache["orders"]


def is_valid_order_id(order_id):
    """True when order_id is 'ORD' followed by exactly six digits."""
    return isinstance(order_id, str) and bool(ORDER_ID_RE.match(order_id))


def get_order_details(order_id):
    """Look up one order in data/processed/orders_clean.csv.

    Returns {'order_id', 'city', 'payment_mode', 'promised_eta_min', 'actual_delivery_min', 'delay_min',
    'order_value_inr', 'membership_level'}, or {'error': ...} when the ID is malformed (it must be ORD followed by
    exactly six digits) or not found.
    """
    if not is_valid_order_id(order_id):
        return {"error": f"malformed order ID {order_id!r}: expected ORD followed by exactly six digits"}
    orders = _orders()
    if order_id not in orders.index:
        return {"error": f"order {order_id} not found"}
    r = orders.loc[order_id]
    return {"order_id": order_id, "city": str(r["city"]), "payment_mode": str(r["payment_mode"]),
            "promised_eta_min": int(r["promised_eta_min"]), "actual_delivery_min": int(r["actual_delivery_min"]),
            "delay_min": int(r["actual_delivery_min"] - r["promised_eta_min"]),
            "order_value_inr": int(r["order_value_inr"]), "membership_level": str(r["membership_level"])}


def compensation_for_delay(delay_min):
    """Policy P01: INR 100 for a delay of 60 minutes or more, INR 50 for 30 minutes or more, otherwise INR 0."""
    for minimum, inr in P01_TIERS_INR:
        if delay_min >= minimum:
            return inr
    return 0


def check_delay_compensation(order_id):
    """Apply policy P01 to one order.

    Returns {'order_id', 'promised_eta_min', 'actual_delivery_min', 'delay_min', 'compensation_inr', 'policy_id': 'P01'},
    or the {'error': ...} of get_order_details.
    """
    d = get_order_details(order_id)
    if "error" in d:
        return d
    return {"order_id": order_id, "promised_eta_min": d["promised_eta_min"],
            "actual_delivery_min": d["actual_delivery_min"], "delay_min": d["delay_min"],
            "compensation_inr": compensation_for_delay(d["delay_min"]), "policy_id": "P01"}


def predict_refund_risk(order_id):
    """Score one order with models/model_v2.pkl (features built with the Part A functions).

    Returns {'order_id', 'risk_probability', 'risk_threshold', 'is_high_risk'} (is_high_risk is True when the
    probability is at or above RISK_THRESHOLD), or {'error': ...}.
    """
    from src.predict import RISK_THRESHOLD, predict_one
    if not is_valid_order_id(order_id):
        return {"error": f"malformed order ID {order_id!r}: expected ORD followed by exactly six digits"}
    orders = _orders()
    if order_id not in orders.index:
        return {"error": f"order {order_id} not found"}
    row = orders.loc[order_id].drop(labels=["refund_requested"]).to_dict()
    p = predict_one(row)
    return {"order_id": order_id, "risk_probability": round(p, 4), "risk_threshold": RISK_THRESHOLD,
            "is_high_risk": bool(p >= RISK_THRESHOLD)}


def search_policy(query):
    """Retrieve the top-3 policy sections for `query` (Part D retrieval).

    Returns {'query', 'results': [{'chunk_id', 'text', 'score'}, ...]} in descending score order.
    """
    from src.rag import retrieve
    if not str(query).strip():
        return {"error": "empty query"}
    res = retrieve(str(query), k=3)
    return {"query": query, "results": [{"chunk_id": r["chunk_id"], "text": r["text"], "score": round(r["score"], 4)}
                                        for r in res]}


TOOLS = {"get_order_details": get_order_details, "check_delay_compensation": check_delay_compensation,
         "predict_refund_risk": predict_refund_risk, "search_policy": search_policy}
