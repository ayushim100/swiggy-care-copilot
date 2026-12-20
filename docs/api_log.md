# API log (Part F)

## Starting the server (localhost only)

From the repository root, with the virtual environment set up as in the README:

```bash
.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000
```

The requests below were sent by `python -m src.api_log` (in a second terminal) to the running server on 2026-12-11,
on an Apple M3 Pro laptop (CPU only). Every request and response is pasted exactly as sent and received.
"Client round trip" is measured by the calling script; "server time" is the `X-Process-Time-Ms` header that `app.py` adds.

Invalid requests are rejected with **HTTP 422** and a JSON error body (pydantic validation), never a crash:

| endpoint | rejected request | reason in the response |
|---|---|---|
| `POST /predict-risk` | #4: `payment_mode = "Bitcoin"`, `order_value_inr = -50` | "Input should be 'UPI', 'Card', 'Cash on Delivery' or 'Wallet'"; "Input should be greater than 0" |
| `POST /predict-risk` | #5: `customer_id` missing | "Field required" |
| `POST /triage` | #9: text is only spaces | "Value error, text must not be blank" |
| `POST /ask` | #15: `session_id` missing | "Field required" |

Request #6 (the first `/triage` call, 6.8 s) includes the one-time loading of the `all-MiniLM-L6-v2` model into memory;
after that, `/triage` and `/ask` answer in about 4 to 20 ms. `/ask` keeps one `Memory` per `session_id`: requests #10 to #12
share session `demo-1`, so #12 ("Will I get any compensation for it?") is answered for ORD000266 from memory.

## Summary of all calls

|   # | endpoint           |   status |   client round trip (ms) |   server time (ms) |
|----:|:-------------------|---------:|-------------------------:|-------------------:|
|   1 | GET /health        |      200 |                      1   |               0.28 |
|   2 | POST /predict-risk |      200 |                     11.6 |              11.01 |
|   3 | POST /predict-risk |      200 |                      5.2 |               4.64 |
|   4 | POST /predict-risk |      422 |                      0.8 |               0.27 |
|   5 | POST /predict-risk |      422 |                      0.8 |               0.28 |
|   6 | POST /triage       |      200 |                   6774.2 |            6773.39 |
|   7 | POST /triage       |      200 |                      5.6 |               4.85 |
|   8 | POST /triage       |      200 |                      4.4 |               3.86 |
|   9 | POST /triage       |      422 |                      0.8 |               0.33 |
|  10 | POST /ask          |      200 |                      8.2 |               7.58 |
|  11 | POST /ask          |      200 |                     20.3 |              19.65 |
|  12 | POST /ask          |      200 |                     16.2 |              15.59 |
|  13 | POST /ask          |      200 |                     12.3 |              11.63 |
|  14 | POST /ask          |      200 |                      6.6 |               5.89 |
|  15 | POST /ask          |      422 |                      0.9 |               0.31 |

## Batch versus real-time prediction (`src/predict.py`)

Output of `python -m src.predict` (saved in `models/predict_timing.txt`):

```text
predict_one average over 100 calls: 3.927 ms per order
predict_batch over 4000 orders: 16.1 ms total, 0.0040 ms per order
max |predict_one - predict_batch| over 20 orders: 0.000e+00
max |predict_one - re-read CSV| over 20 orders: 1.435e-08
risky orders at threshold 0.2 : 1735
```

| mode | function | orders | total time | time per order |
|---|---|--:|--:|--:|
| Real time | `predict_one(order_dict)`, average of 100 calls | 1 per call | 3.927 ms per call | **3.927 ms** |
| Batch | `predict_batch("data/processed/orders_clean.csv", "data/processed/risk_scores.csv")` | 4,000 | 16.1 ms | **0.0040 ms** |

Batch scoring is about 1,000 times cheaper per order because the features, the segment lookup and the XGBoost call run once
over a whole table instead of once per order. The two modes agree: for the first 20 orders the in-memory probabilities from
`predict_batch` equal those from `predict_one` exactly (largest difference 0.000e+00, well within 1e-9); after writing and
re-reading the CSV the largest difference is 1.435e-08 (within 1e-6).

**Which mode for which care use case.** Use **batch** for the nightly (or hourly) proactive list: score every recent order, sort
by risk, and give care managers the orders above `RISK_THRESHOLD` to check before the customer complains; latency does not matter
there, and batch is the cheapest and easiest to audit (one file per run, 1,735 of 4,000 orders flagged at 0.2). Use **real time**
(`/predict-risk`, and `predict_refund_risk` inside `/ask`) when a customer is in a live chat or a new ticket arrives: the agent needs
the score for that one order within the conversation, and about 4 ms per order is well within a chat response.

## All request / response pairs

### 1. GET /health -> HTTP 200 (1.0 ms round trip, server 0.28 ms)

Response:
```json
{
 "status": "ok",
 "model_version": "v2",
 "risk_threshold": 0.2
}
```

### 2. POST /predict-risk -> HTTP 200 (11.6 ms round trip, server 11.01 ms)

Request:
```json
{
 "order_id": "ORD000266",
 "customer_id": "C0861",
 "order_date": "2026-05-08",
 "order_hour": 22,
 "city": "Bengaluru",
 "city_tier": "Metro",
 "cuisine_category": "North Indian",
 "membership_level": "Gold",
 "payment_mode": "UPI",
 "weather": "Clear",
 "items_count": 2,
 "order_value_inr": 406,
 "delivery_distance_km": 2.5,
 "promised_eta_min": 30,
 "actual_delivery_min": 134,
 "restaurant_rating": 3.7,
 "customer_age": 35.0,
 "customer_tenure_days": 899,
 "orders_last_90d": 15,
 "avg_order_value_inr": 338
}
```
Response:
```json
{
 "order_id": "ORD000266",
 "risk_probability": 0.838423,
 "risk_threshold": 0.2,
 "is_risky": true,
 "model_version": "v2"
}
```

### 3. POST /predict-risk -> HTTP 200 (5.2 ms round trip, server 4.64 ms)

Request:
```json
{
 "order_id": "ORD000002",
 "customer_id": "C0973",
 "order_date": "2026-06-02",
 "order_hour": 16,
 "city": "Hyderabad",
 "city_tier": "Metro",
 "cuisine_category": "Fast Food",
 "membership_level": "Silver",
 "payment_mode": "UPI",
 "weather": "Rain",
 "items_count": 6,
 "order_value_inr": 688,
 "delivery_distance_km": 3.5,
 "promised_eta_min": 29,
 "actual_delivery_min": 37,
 "restaurant_rating": 3.2,
 "customer_age": 26.0,
 "customer_tenure_days": 347,
 "orders_last_90d": 8,
 "avg_order_value_inr": 811
}
```
Response:
```json
{
 "order_id": "ORD000002",
 "risk_probability": 0.209737,
 "risk_threshold": 0.2,
 "is_risky": true,
 "model_version": "v2"
}
```

### 4. POST /predict-risk -> HTTP 422 (0.8 ms round trip, server 0.27 ms)

Request:
```json
{
 "order_id": "ORD000002",
 "customer_id": "C0973",
 "order_date": "2026-06-02",
 "order_hour": 16,
 "city": "Hyderabad",
 "city_tier": "Metro",
 "cuisine_category": "Fast Food",
 "membership_level": "Silver",
 "payment_mode": "Bitcoin",
 "weather": "Rain",
 "items_count": 6,
 "order_value_inr": -50,
 "delivery_distance_km": 3.5,
 "promised_eta_min": 29,
 "actual_delivery_min": 37,
 "restaurant_rating": 3.2,
 "customer_age": 26.0,
 "customer_tenure_days": 347,
 "orders_last_90d": 8,
 "avg_order_value_inr": 811
}
```
Response:
```json
{
 "detail": [
  {
   "type": "literal_error",
   "loc": [
    "body",
    "payment_mode"
   ],
   "msg": "Input should be 'UPI', 'Card', 'Cash on Delivery' or 'Wallet'",
   "input": "Bitcoin",
   "ctx": {
    "expected": "'UPI', 'Card', 'Cash on Delivery' or 'Wallet'"
   }
  },
  {
   "type": "greater_than",
   "loc": [
    "body",
    "order_value_inr"
   ],
   "msg": "Input should be greater than 0",
   "input": -50,
   "ctx": {
    "gt": 0.0
   }
  }
 ]
}
```

### 5. POST /predict-risk -> HTTP 422 (0.8 ms round trip, server 0.28 ms)

Request:
```json
{
 "order_id": "ORD000047",
 "order_date": "2026-04-27",
 "order_hour": 20,
 "city": "Bengaluru",
 "city_tier": "Metro",
 "cuisine_category": "North Indian",
 "membership_level": "Silver",
 "payment_mode": "UPI",
 "weather": "Clear",
 "items_count": 5,
 "order_value_inr": 751,
 "delivery_distance_km": 4.8,
 "promised_eta_min": 41,
 "actual_delivery_min": 99,
 "restaurant_rating": 4.2,
 "customer_age": 27.0,
 "customer_tenure_days": 431,
 "orders_last_90d": 7,
 "avg_order_value_inr": 746
}
```
Response:
```json
{
 "detail": [
  {
   "type": "missing",
   "loc": [
    "body",
    "customer_id"
   ],
   "msg": "Field required",
   "input": {
    "order_id": "ORD000047",
    "order_date": "2026-04-27",
    "order_hour": 20,
    "city": "Bengaluru",
    "city_tier": "Metro",
    "cuisine_category": "North Indian",
    "membership_level": "Silver",
    "payment_mode": "UPI",
    "weather": "Clear",
    "items_count": 5,
    "order_value_inr": 751,
    "delivery_distance_km": 4.8,
    "promised_eta_min": 41,
    "actual_delivery_min": 99,
    "restaurant_rating": 4.2,
    "customer_age": 27.0,
    "customer_tenure_days": 431,
    "orders_last_90d": 7,
    "avg_order_value_inr": 746
   }
  }
 ]
}
```

### 6. POST /triage -> HTTP 200 (6774.2 ms round trip, server 6773.39 ms)

Request:
```json
{
 "text": "my order has not arrived and it is late"
}
```
Response:
```json
{
 "category": "late_delivery",
 "confidence": 0.9835
}
```

### 7. POST /triage -> HTTP 200 (5.6 ms round trip, server 4.85 ms)

Request:
```json
{
 "text": "Money got debited from my account but the order was not confirmed!!!"
}
```
Response:
```json
{
 "category": "payment_failure",
 "confidence": 0.984
}
```

### 8. POST /triage -> HTTP 200 (4.4 ms round trip, server 3.86 ms)

Request:
```json
{
 "text": "the app crashes every time I open the cart @support #worstservice"
}
```
Response:
```json
{
 "category": "app_or_account",
 "confidence": 0.985
}
```

### 9. POST /triage -> HTTP 422 (0.8 ms round trip, server 0.33 ms)

Request:
```json
{
 "text": "   "
}
```
Response:
```json
{
 "detail": [
  {
   "type": "value_error",
   "loc": [
    "body",
    "text"
   ],
   "msg": "Value error, text must not be blank",
   "input": "   ",
   "ctx": {
    "error": {}
   }
  }
 ]
}
```

### 10. POST /ask -> HTTP 200 (8.2 ms round trip, server 7.58 ms)

Request:
```json
{
 "message": "Hi, I am Aarav from Pune.",
 "session_id": "demo-1"
}
```
Response:
```json
{
 "session_id": "demo-1",
 "answer": "Hello Aarav from Pune, welcome to Swiggy Care. How can I help you with your order today? [MEMORY]",
 "tools_called": [],
 "trace": [
  {
   "thought": "G1: a greeting or self-introduction with no question, so no tool is needed; I note the key facts.",
   "action": "read_key_facts",
   "action_input": {
    "keys": [
     "name",
     "city"
    ]
   },
   "observation": {
    "key_facts": {
     "name": "Aarav",
     "city": "Pune"
    }
   }
  },
  {
   "thought": "I have the observations, so I build the prompt and ask the mock LLM for the grounded answer.",
   "action": "mock_llm",
   "action_input": {
    "context_tags": [
     "MEMORY"
    ]
   },
   "observation": "Hello Aarav from Pune, welcome to Swiggy Care. How can I help you with your order today? [MEMORY]"
  }
 ]
}
```

### 11. POST /ask -> HTTP 200 (20.3 ms round trip, server 19.65 ms)

Request:
```json
{
 "message": "My order ORD000266 was very late.",
 "session_id": "demo-1"
}
```
Response:
```json
{
 "session_id": "demo-1",
 "answer": "Order ORD000266 was delivered with a delay of 104 minutes (promised 30 minutes, actual 134 minutes). Under policy P01 a delay of 60 minutes or more earns a wallet credit of INR 100, added automatically within 24 hours. [P01]",
 "tools_called": [
  "get_order_details",
  "check_delay_compensation",
  "predict_refund_risk"
 ],
 "trace": [
  {
   "thought": "O1: the message contains the well-formed order ID ORD000266, so I look the order up first.",
   "action": "get_order_details",
   "action_input": {
    "order_id": "ORD000266"
   },
   "observation": {
    "order_id": "ORD000266",
    "city": "Bengaluru",
    "payment_mode": "UPI",
    "promised_eta_min": 30,
    "actual_delivery_min": 134,
    "delay_min": 104,
    "order_value_inr": 406,
    "membership_level": "Gold"
   }
  },
  {
   "thought": "The order exists, so I apply policy P01 to its delay.",
   "action": "check_delay_compensation",
   "action_input": {
    "order_id": "ORD000266"
   },
   "observation": {
    "order_id": "ORD000266",
    "promised_eta_min": 30,
    "actual_delivery_min": 134,
    "delay_min": 104,
    "compensation_inr": 100,
    "policy_id": "P01"
   }
  },
  {
   "thought": "A valid order ID is available, so I also score its refund risk with model v2.",
   "action": "predict_refund_risk",
   "action_input": {
    "order_id": "ORD000266"
   },
   "observation": {
    "order_id": "ORD000266",
    "risk_probability": 0.8384,
    "risk_threshold": 0.2,
    "is_high_risk": true
   }
  },
  {
   "thought": "I have the observations, so I build the prompt and ask the mock LLM for the grounded answer.",
   "action": "mock_llm",
   "action_input": {
    "context_tags": [
     "P01",
     "TOOL"
    ]
   },
   "observation": "Order ORD000266 was delivered with a delay of 104 minutes (promised 30 minutes, actual 134 minutes). Under policy P01 a delay of 60 minutes or more earns a wallet credit of INR 100, added automatically within 24 hours. [P01]"
  }
 ]
}
```

### 12. POST /ask -> HTTP 200 (16.2 ms round trip, server 15.59 ms)

Request:
```json
{
 "message": "Will I get any compensation for it?",
 "session_id": "demo-1"
}
```
Response:
```json
{
 "session_id": "demo-1",
 "answer": "Order ORD000266 was delivered with a delay of 104 minutes (promised 30 minutes, actual 134 minutes). Under policy P01 a delay of 60 minutes or more earns a wallet credit of INR 100, added automatically within 24 hours. [P01]",
 "tools_called": [
  "get_order_details",
  "check_delay_compensation",
  "predict_refund_risk"
 ],
 "trace": [
  {
   "thought": "O2: the message has no order ID, so I take the last order ID from the key facts.",
   "action": "read_key_facts",
   "action_input": {
    "keys": [
     "last_order_id"
    ]
   },
   "observation": {
    "last_order_id": "ORD000266"
   }
  },
  {
   "thought": "O2: no order ID in the message, but it is about lateness or compensation and memory holds ORD000266, so I look the order up first.",
   "action": "get_order_details",
   "action_input": {
    "order_id": "ORD000266"
   },
   "observation": {
    "order_id": "ORD000266",
    "city": "Bengaluru",
    "payment_mode": "UPI",
    "promised_eta_min": 30,
    "actual_delivery_min": 134,
    "delay_min": 104,
    "order_value_inr": 406,
    "membership_level": "Gold"
   }
  },
  {
   "thought": "The order exists, so I apply policy P01 to its delay.",
   "action": "check_delay_compensation",
   "action_input": {
    "order_id": "ORD000266"
   },
   "observation": {
    "order_id": "ORD000266",
    "promised_eta_min": 30,
    "actual_delivery_min": 134,
    "delay_min": 104,
    "compensation_inr": 100,
    "policy_id": "P01"
   }
  },
  {
   "thought": "A valid order ID is available, so I also score its refund risk with model v2.",
   "action": "predict_refund_risk",
   "action_input": {
    "order_id": "ORD000266"
   },
   "observation": {
    "order_id": "ORD000266",
    "risk_probability": 0.8384,
    "risk_threshold": 0.2,
    "is_high_risk": true
   }
  },
  {
   "thought": "I have the observations, so I build the prompt and ask the mock LLM for the grounded answer.",
   "action": "mock_llm",
   "action_input": {
    "context_tags": [
     "P01",
     "TOOL"
    ]
   },
   "observation": "Order ORD000266 was delivered with a delay of 104 minutes (promised 30 minutes, actual 134 minutes). Under policy P01 a delay of 60 minutes or more earns a wallet credit of INR 100, added automatically within 24 hours. [P01]"
  }
 ]
}
```

### 13. POST /ask -> HTTP 200 (12.3 ms round trip, server 11.63 ms)

Request:
```json
{
 "message": "How long does a card refund take?",
 "session_id": "demo-2"
}
```
Response:
```json
{
 "session_id": "demo-2",
 "answer": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
 "tools_called": [
  "search_policy"
 ],
 "trace": [
  {
   "thought": "P1: no order tool applies and the message (class refund_status) needs a policy answer, so I search the handbook.",
   "action": "search_policy",
   "action_input": {
    "query": "How long does a card refund take?"
   },
   "observation": {
    "query": "How long does a card refund take?",
    "results": [
     {
      "chunk_id": "P02",
      "text": "P02 - Refund Timelines\nApproved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed.",
      "score": 0.6708
     },
     {
      "chunk_id": "P05",
      "text": "P05 - Failed Payments with Amount Deducted\nIf money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.",
      "score": 0.3199
     },
     {
      "chunk_id": "P01",
      "text": "P01 - Late Delivery Compensation\nWhen an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.",
      "score": 0.3009
     }
    ]
   }
  },
  {
   "thought": "I have the observations, so I build the prompt and ask the mock LLM for the grounded answer.",
   "action": "mock_llm",
   "action_input": {
    "context_tags": [
     "P02",
     "P05",
     "P01"
    ]
   },
   "observation": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]"
  }
 ]
}
```

### 14. POST /ask -> HTTP 200 (6.6 ms round trip, server 5.89 ms)

Request:
```json
{
 "message": "Where is ORD00026?",
 "session_id": "demo-3"
}
```
Response:
```json
{
 "session_id": "demo-3",
 "answer": "Sorry, ORD00026 is not a valid order ID. Order IDs are ORD followed by six digits, for example ORD000266. Please check it and send it again.",
 "tools_called": [],
 "trace": [
  {
   "thought": "V2: ORD00026 is not ORD followed by exactly six digits, so no tool may be called.",
   "action": "refuse",
   "action_input": {
    "text": "Where is ORD00026?"
   },
   "observation": "no tool called"
  }
 ]
}
```

### 15. POST /ask -> HTTP 422 (0.9 ms round trip, server 0.31 ms)

Request:
```json
{
 "message": "Where is my order?"
}
```
Response:
```json
{
 "detail": [
  {
   "type": "missing",
   "loc": [
    "body",
    "session_id"
   ],
   "msg": "Field required",
   "input": {
    "message": "Where is my order?"
   }
  }
 ]
}
```

