"""
Shared core logic: CSV ingestion, NL->SQL via Groq, SQL guardrails, and
rule-based anomaly detection. No UI or web-framework imports here on
purpose, so both app.py (Streamlit UI) and api.py (FastAPI REST API) can
import and share the exact same behavior.

Compatible with Python 3.8+.
"""
import json
import os
import re
import sqlite3

import pandas as pd
import requests

CSV_PATH = os.path.join(os.path.dirname(__file__), "support_tickets.csv")
TABLE_NAME = "tickets"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MAX_ROWS = 500
DEFAULT_MODEL = "llama-3.3-70b-versatile"

FORBIDDEN_KEYWORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|ATTACH|DETACH|PRAGMA|VACUUM|TRUNCATE)\b",
    re.IGNORECASE,
)

SQL_SYSTEM_PROMPT = """You are a SQL generator for a customer support ticket database.
You will be given a table schema and a user's natural language question.
Respond with ONLY a single valid SQLite SELECT query that answers the question.
Rules:
- Output ONLY the SQL query. No markdown fences, no explanation, no preamble.
- Only generate SELECT statements. Never INSERT, UPDATE, DELETE, DROP, ALTER, etc.
- Use only the table and columns described in the schema.
- For "unresolved" tickets, use status IN ('Open', 'Escalated').
- If the question is ambiguous, make the most reasonable interpretation.
"""

ANSWER_SYSTEM_PROMPT = """You are a helpful assistant summarizing SQL query results
about customer support tickets in one or two clear, concise sentences for a
non-technical user. Use the actual numbers from the data provided. Do not
invent any numbers that aren't present in the data. If the result set is
empty, say so plainly."""


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
def load_data(csv_path=CSV_PATH):
    """Load the CSV, clean it, and load it into an in-memory SQLite DB.
    Returns (dataframe, sqlite_connection)."""
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
    for col in ["response_time_hrs", "resolution_time_hrs", "customer_rating"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["category", "priority", "status", "agent_id"]:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    conn = sqlite3.connect(":memory:", check_same_thread=False)
    df_store = df.copy()
    df_store["created_at"] = df_store["created_at"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df_store.to_sql(TABLE_NAME, conn, if_exists="replace", index=False)
    return df, conn


def get_schema_description(conn):
    cols = conn.execute("PRAGMA table_info({})".format(TABLE_NAME)).fetchall()
    col_lines = ["  - {} ({})".format(c[1], c[2]) for c in cols]

    def distinct(col):
        rows = conn.execute(
            "SELECT DISTINCT {} FROM {} WHERE {} IS NOT NULL LIMIT 10".format(col, TABLE_NAME, col)
        ).fetchall()
        return ", ".join(str(r[0]) for r in rows)

    date_range = conn.execute("SELECT MIN(created_at), MAX(created_at) FROM {}".format(TABLE_NAME)).fetchone()

    return (
        "Table: {}\nColumns:\n{}\n\n"
        "Notes:\n"
        "  - resolution_time_hrs and customer_rating are NULL for tickets that are not Resolved.\n"
        "  - created_at is 'YYYY-MM-DD HH:MM:SS'.\n\n"
        "Sample values:\n"
        "  category: {}\n  priority: {}\n  status: {}\n  agent_id: {}\n\n"
        "created_at range: {} to {}\n"
    ).format(
        TABLE_NAME, "\n".join(col_lines),
        distinct("category"), distinct("priority"), distinct("status"), distinct("agent_id"),
        date_range[0], date_range[1],
    )


# --------------------------------------------------------------------------
# Groq LLM calls
# --------------------------------------------------------------------------
def call_groq(api_key, model, messages, temperature=0.0):
    if not api_key:
        raise RuntimeError(
            "No Groq API key provided. Get a free key at https://console.groq.com"
        )
    resp = requests.post(
        GROQ_URL,
        headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json"},
        json={"model": model, "messages": messages, "temperature": temperature, "max_tokens": 512},
        timeout=30,
    )
    if resp.status_code != 200:
        raise RuntimeError("Groq API error {}: {}".format(resp.status_code, resp.text[:400]))
    return resp.json()["choices"][0]["message"]["content"].strip()


def strip_fences(text):
    text = text.strip()
    text = re.sub(r"^```(sql|SQL)?", "", text).strip()
    text = re.sub(r"```$", "", text).strip()
    return text


def generate_sql(api_key, model, question, schema):
    messages = [
        {"role": "system", "content": SQL_SYSTEM_PROMPT},
        {"role": "user", "content": "Schema:\n{}\n\nQuestion: {}\n\nSQL:".format(schema, question)},
    ]
    return strip_fences(call_groq(api_key, model, messages))


def summarize_result(api_key, model, question, columns, rows):
    payload = {"columns": columns, "rows": [list(r) for r in rows[:25]], "total_rows_returned": len(rows)}
    messages = [
        {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
        {"role": "user", "content": "Question: {}\n\nSQL result (JSON): {}\n\nAnswer:".format(
            question, json.dumps(payload, default=str))},
    ]
    return call_groq(api_key, model, messages)


# --------------------------------------------------------------------------
# SQL guardrails + execution
# --------------------------------------------------------------------------
def validate_sql(sql):
    cleaned = sql.strip().rstrip(";")
    if not cleaned:
        raise ValueError("Empty SQL generated.")
    if ";" in cleaned:
        raise ValueError("Multiple SQL statements are not allowed.")
    if not re.match(r"^\s*SELECT\b", cleaned, re.IGNORECASE):
        raise ValueError("Only SELECT queries are allowed.")
    if FORBIDDEN_KEYWORDS.search(cleaned):
        raise ValueError("Query contains a forbidden keyword.")
    if TABLE_NAME.lower() not in cleaned.lower():
        raise ValueError("Query must reference the '{}' table.".format(TABLE_NAME))
    if not re.search(r"\bLIMIT\s+\d+\b", cleaned, re.IGNORECASE):
        cleaned = "{} LIMIT {}".format(cleaned, MAX_ROWS)
    return cleaned


def execute_sql(conn, sql):
    cur = conn.execute(sql)
    columns = [d[0] for d in cur.description] if cur.description else []
    rows = cur.fetchall()
    return columns, rows


def answer_question(conn, api_key, model, question):
    """Full NL question pipeline: generate SQL, validate, execute, one
    repair attempt on failure, then phrase a natural-language answer.
    Returns a dict: {sql, error, answer, columns, rows}."""
    schema = get_schema_description(conn)
    raw_sql = ""
    try:
        raw_sql = generate_sql(api_key, model, question, schema)
        safe_sql = validate_sql(raw_sql)
        columns, rows = execute_sql(conn, safe_sql)
    except (ValueError, sqlite3.Error) as first_err:
        try:
            repair_q = "{}\n\n(Previous attempt '{}' failed with: {}. Give a corrected query.)".format(
                question, raw_sql, first_err)
            raw_sql = generate_sql(api_key, model, repair_q, schema)
            safe_sql = validate_sql(raw_sql)
            columns, rows = execute_sql(conn, safe_sql)
        except Exception as second_err:
            return {"sql": raw_sql, "error": str(second_err), "answer": "", "columns": [], "rows": []}
    except Exception as e:
        return {"sql": "", "error": str(e), "answer": "", "columns": [], "rows": []}

    try:
        answer = summarize_result(api_key, model, question, columns, rows)
    except Exception as e:
        answer = "(Could not phrase a summary: {}) Raw rows: {}".format(e, rows[:5])

    return {"sql": safe_sql, "error": None, "answer": answer, "columns": columns, "rows": rows}


# --------------------------------------------------------------------------
# Anomaly detection (rule-based, no LLM)
# --------------------------------------------------------------------------
def detect_long_resolution(df):
    resolved = df[df["status"] == "Resolved"].dropna(subset=["resolution_time_hrs"])
    if resolved.empty:
        return []
    mean = resolved["resolution_time_hrs"].mean()
    std = resolved["resolution_time_hrs"].std()
    threshold = mean + 2.0 * std
    flagged = resolved[resolved["resolution_time_hrs"] > threshold]
    out = []
    for _, row in flagged.iterrows():
        out.append({
            "ticket_id": row["ticket_id"], "type": "long_resolution", "severity": "medium",
            "agent_id": row["agent_id"],
            "detail": "Resolution took {:.1f}h, vs. average {:.1f}h (threshold {:.1f}h).".format(
                row["resolution_time_hrs"], mean, threshold),
        })
    return out


def detect_sla_breaches(df, sla_hours=24, reference_time=None):
    now = pd.Timestamp(reference_time) if reference_time else df["created_at"].max()
    unresolved = df[df["status"].isin(["Open", "Escalated"])]
    hp = unresolved[unresolved["priority"].isin(["High", "Critical"])].copy()
    if hp.empty:
        return []
    hp["age_hrs"] = (now - hp["created_at"]).dt.total_seconds() / 3600
    breaches = hp[hp["age_hrs"] > sla_hours]
    out = []
    for _, row in breaches.iterrows():
        severity = "critical" if row["priority"] == "Critical" else "high"
        out.append({
            "ticket_id": row["ticket_id"], "type": "sla_breach", "severity": severity,
            "agent_id": row["agent_id"],
            "detail": "{} priority ticket has been {} for {:.1f}h (SLA: {}h), created {}.".format(
                row["priority"], row["status"], row["age_hrs"], sla_hours, row["created_at"]),
        })
    return out


def detect_low_rated_agents(df):
    rated = df.dropna(subset=["customer_rating"])
    if rated.empty:
        return []
    agent_avg = rated.groupby("agent_id")["customer_rating"].mean()
    if len(agent_avg) < 2:
        return []
    mean = agent_avg.mean()
    std = agent_avg.std()
    threshold = mean - 1.5 * std
    flagged = agent_avg[agent_avg < threshold]
    out = []
    for agent_id, avg in flagged.items():
        out.append({
            "ticket_id": "", "type": "low_rated_agent", "severity": "medium", "agent_id": agent_id,
            "detail": "Agent {} has average rating {:.2f}, vs. overall average {:.2f} (threshold {:.2f}).".format(
                agent_id, avg, mean, threshold),
        })
    return out


def detect_all(df, sla_hours=24, reference_time=None, types=None):
    detectors = {
        "long_resolution": lambda: detect_long_resolution(df),
        "sla_breach": lambda: detect_sla_breaches(df, sla_hours, reference_time),
        "low_rated_agent": lambda: detect_low_rated_agents(df),
    }
    selected = types or list(detectors.keys())
    results = []
    for t in selected:
        if t in detectors:
            results.extend(detectors[t]())
    return results
