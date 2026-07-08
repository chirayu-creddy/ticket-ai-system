"""
REST API for the AI-Powered Support Ticket Analysis system.

Run with:
    uvicorn api:app --host 0.0.0.0 --port 8000

Then open http://localhost:8000/docs for interactive Swagger docs.

Endpoints:
  GET  /health              - health check
  POST /query                - natural language question -> LLM->SQL->answer
  GET  /anomalies            - rule-based anomaly detection
  GET  /tickets/{ticket_id}  - look up a single ticket
  GET  /stats/summary        - dataset overview

Groq API key: set the GROQ_API_KEY environment variable before starting
the server (Windows CMD: `set GROQ_API_KEY=your_key_here`), or pass an
api_key field in the /query request body to override it per-request.
This shares all its logic with app.py (the Streamlit UI) via core.py.
"""
import os
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import core

app = FastAPI(
    title="AI Support Ticket Analysis API",
    description="Query support ticket data in natural language and detect anomalies.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_df = None
_conn = None


def get_data():
    global _df, _conn
    if _df is None:
        _df, _conn = core.load_data()
    return _df, _conn


class QueryRequest(BaseModel):
    question: str
    api_key: Optional[str] = None  # optional override; else uses GROQ_API_KEY env var
    model: Optional[str] = None


class QueryResponse(BaseModel):
    question: str
    sql: str
    answer: str
    columns: list
    rows: list
    error: Optional[str] = None


@app.get("/health")
def health():
    try:
        df, _ = get_data()
        return {"status": "ok", "tickets_loaded": len(df)}
    except Exception as e:
        return {"status": "degraded", "error": str(e)}


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if not req.question or not req.question.strip():
        raise HTTPException(status_code=400, detail="'question' must not be empty.")

    _, conn = get_data()
    api_key = req.api_key or os.environ.get("GROQ_API_KEY", "")
    model = req.model or core.DEFAULT_MODEL

    if not api_key:
        raise HTTPException(
            status_code=400,
            detail=(
                "No Groq API key found. Either set the GROQ_API_KEY environment "
                "variable before starting the server, or pass 'api_key' in the request body."
            ),
        )

    result = core.answer_question(conn, api_key, model, req.question)
    return QueryResponse(
        question=req.question,
        sql=result["sql"],
        answer=result["answer"],
        columns=result["columns"],
        rows=[list(r) for r in result["rows"]],
        error=result["error"],
    )


@app.get("/anomalies")
def anomalies(
    type: Optional[str] = Query(
        None, description="Filter by type: long_resolution, sla_breach, low_rated_agent"
    ),
    sla_hours: int = Query(24, description="SLA threshold in hours for unresolved high/critical tickets"),
    reference_time: Optional[str] = Query(None, description="Override 'now', e.g. 2024-03-31 00:00:00"),
):
    df, _ = get_data()
    types = [type] if type else None
    results = core.detect_all(df, sla_hours=sla_hours, reference_time=reference_time, types=types)
    summary = {}
    for a in results:
        summary[a["type"]] = summary.get(a["type"], 0) + 1
    return {"total": len(results), "by_type": summary, "anomalies": results}


@app.get("/tickets/{ticket_id}")
def get_ticket(ticket_id: str):
    df, _ = get_data()
    match = df[df["ticket_id"] == ticket_id]
    if match.empty:
        raise HTTPException(status_code=404, detail="Ticket {} not found.".format(ticket_id))
    row = match.iloc[0].astype(str).to_dict()
    return row


@app.get("/stats/summary")
def stats_summary():
    df, _ = get_data()
    avg_rating = df["customer_rating"].dropna().mean()
    return {
        "total_tickets": len(df),
        "by_status": df["status"].value_counts().to_dict(),
        "by_priority": df["priority"].value_counts().to_dict(),
        "by_category": df["category"].value_counts().to_dict(),
        "avg_customer_rating": round(float(avg_rating), 2) if pd_notna(avg_rating) else None,
    }


def pd_notna(x):
    import pandas as pd
    return pd.notna(x)
