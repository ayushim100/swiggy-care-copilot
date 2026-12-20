"""Part F: send real requests to the locally running API and write the request/response log.

1. Start the server:   .venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000
2. In a second terminal: python -m src.api_log
Writes models/api_requests.md (pasted into docs/api_log.md). Times are measured by the client (round trip on
localhost) and by the server (X-Process-Time-Ms header).
"""
import json
import os
import time

import httpx
import pandas as pd

BASE = "http://127.0.0.1:8000"


def order_payload(order_id):
    clean = pd.read_csv(os.path.join("data", "processed", "orders_clean.csv"))
    row = clean[clean.order_id == order_id].iloc[0].drop(["refund_requested", "is_high_value_order"]).to_dict()
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()}


def main():
    client = httpx.Client(base_url=BASE, timeout=120)
    for _ in range(120):                                   # wait for the server to be ready
        try:
            if client.get("/health").status_code == 200:
                break
        except httpx.TransportError:
            time.sleep(1)
    bad_order = order_payload("ORD000002")
    bad_order.update({"payment_mode": "Bitcoin", "order_value_inr": -50})
    no_customer = order_payload("ORD000047")
    no_customer.pop("customer_id")
    calls = [
        ("GET", "/health", None),
        ("POST", "/predict-risk", order_payload("ORD000266")),
        ("POST", "/predict-risk", order_payload("ORD000002")),
        ("POST", "/predict-risk", bad_order),
        ("POST", "/predict-risk", no_customer),
        ("POST", "/triage", {"text": "my order has not arrived and it is late"}),
        ("POST", "/triage", {"text": "Money got debited from my account but the order was not confirmed!!!"}),
        ("POST", "/triage", {"text": "the app crashes every time I open the cart @support #worstservice"}),
        ("POST", "/triage", {"text": "   "}),
        ("POST", "/ask", {"message": "Hi, I am Aarav from Pune.", "session_id": "demo-1"}),
        ("POST", "/ask", {"message": "My order ORD000266 was very late.", "session_id": "demo-1"}),
        ("POST", "/ask", {"message": "Will I get any compensation for it?", "session_id": "demo-1"}),
        ("POST", "/ask", {"message": "How long does a card refund take?", "session_id": "demo-2"}),
        ("POST", "/ask", {"message": "Where is ORD00026?", "session_id": "demo-3"}),
        ("POST", "/ask", {"message": "Where is my order?"}),
    ]
    lines = ["# Output of `python -m src.api_log`", ""]
    rows = []
    for i, (method, path, body) in enumerate(calls, 1):
        t0 = time.perf_counter()
        r = client.request(method, path, json=body)
        ms = (time.perf_counter() - t0) * 1000
        server_ms = r.headers.get("x-process-time-ms")
        rows.append({"#": i, "endpoint": f"{method} {path}", "status": r.status_code,
                     "client round trip (ms)": round(ms, 1), "server time (ms)": server_ms})
        lines += [f"### {i}. {method} {path} -> HTTP {r.status_code} ({ms:.1f} ms round trip, server {server_ms} ms)", ""]
        if body is not None:
            lines += ["Request:", "```json", json.dumps(body, indent=1), "```"]
        lines += ["Response:", "```json", json.dumps(r.json(), indent=1), "```", ""]
    lines = lines[:2] + [pd.DataFrame(rows).to_markdown(index=False), ""] + lines[2:]
    text = "\n".join(lines) + "\n"
    print(text)
    with open(os.path.join("models", "api_requests.md"), "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
