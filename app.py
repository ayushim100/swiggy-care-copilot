"""Part F: FastAPI service for the Swiggy Care Copilot (localhost only).

Start from the repository root:
    .venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000

Endpoints
    GET  /health        status, model version, risk threshold
    POST /predict-risk  one cleaned order -> refund-risk probability, threshold, flag   (src.predict.predict_one)
    POST /triage        ticket text -> category and confidence                         (src.text.classify_ticket)
    POST /ask           message + session_id -> agent answer and trace                 (src.agent.run_agent)
Invalid payloads are rejected by pydantic with HTTP 422 and a JSON error body; unexpected failures return HTTP 500 JSON.
"""
import src  # noqa: F401  (sets OMP_NUM_THREADS before torch / xgboost load)

import datetime as dt
import time
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from src.agent import run_agent
from src.memory import Memory
from src.predict import DEFAULT_VERSION, RISK_THRESHOLD, load_model, predict_one
from src.text import classify_ticket

app = FastAPI(title="Swiggy Care Copilot", version="1.0.0")
SESSIONS: dict[str, Memory] = {}


@app.middleware("http")
async def add_timing(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - t0) * 1000:.2f}"
    return response


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"error": "internal error", "detail": str(exc)})


# ------------------------------------------------------------------ schemas
class OrderIn(BaseModel):
    """The cleaned-order fields predict_one needs (everything except refund_requested)."""
    order_id: str = Field(pattern=r"^ORD\d{6}$")
    customer_id: str = Field(pattern=r"^C\d{4}$")
    order_date: dt.date
    order_hour: int = Field(ge=0, le=23)
    city: str = Field(min_length=1)
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(ge=1, le=50)
    order_value_inr: float = Field(gt=0)
    delivery_distance_km: float = Field(gt=0, le=100)
    promised_eta_min: int = Field(gt=0)
    actual_delivery_min: int = Field(gt=0)
    restaurant_rating: float = Field(ge=1, le=5)
    customer_age: float = Field(ge=13, le=110)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(gt=0)


class TriageIn(BaseModel):
    text: str = Field(min_length=1, max_length=2000)

    @field_validator("text")
    @classmethod
    def not_blank(cls, v):
        if not v.strip():
            raise ValueError("text must not be blank")
        return v


class AskIn(BaseModel):
    message: str = Field(max_length=2000)
    session_id: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_\-]+$")


# ------------------------------------------------------------------ endpoints
@app.get("/health")
def health():
    load_model(DEFAULT_VERSION)
    return {"status": "ok", "model_version": DEFAULT_VERSION, "risk_threshold": RISK_THRESHOLD}


@app.post("/predict-risk")
def predict_risk(order: OrderIn):
    record = order.model_dump()
    record["order_date"] = record["order_date"].isoformat()
    try:
        p = predict_one(record)
    except Exception as exc:                                  # e.g. a value the feature builder cannot handle
        raise HTTPException(status_code=400, detail=f"could not score this order: {exc}")
    return {"order_id": order.order_id, "risk_probability": round(p, 6), "risk_threshold": RISK_THRESHOLD,
            "is_risky": p >= RISK_THRESHOLD, "model_version": DEFAULT_VERSION}


@app.post("/triage")
def triage(body: TriageIn):
    category, confidence = classify_ticket(body.text)
    return {"category": category, "confidence": round(confidence, 4)}


@app.post("/ask")
def ask(body: AskIn):
    memory = SESSIONS.setdefault(body.session_id, Memory())
    result = run_agent(body.message, memory)
    return jsonable_encoder({"session_id": body.session_id, "answer": result["answer"],
                             "tools_called": result["tools_called"], "trace": result["trace"]})
