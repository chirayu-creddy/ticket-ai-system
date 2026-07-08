# AI-Powered Support Ticket Analysis — REST API + UI

Satisfies all requirements:
- Ingests `support_tickets.csv` into a queryable SQLite store
- Answers natural-language questions (Groq LLM: NL → SQL → answer)
- Detects anomalies (long resolution times, unresolved high-priority
  tickets past SLA, low-rated agents) — rule-based, deterministic
- Exposes functionality via **both** a REST API (`api.py`, FastAPI) and a
  minimal UI (`app.py`, Streamlit) — they share the exact same logic via
  `core.py`, so behavior is identical in both places.

Tested on Python 3.8+.

## Files
```
core.py                # shared logic: ingestion, NL->SQL, guardrails, anomalies
app.py                 # Streamlit UI (run this for the browser app)
api.py                 # FastAPI REST API (run this for the API)
support_tickets.csv    # dataset
requirements.txt
```

## Setup

```cmd
pip install -r requirements.txt
```

Get a free Groq API key at https://console.groq.com (no credit card).

## Run the UI

```cmd
streamlit run app.py
```
Open http://localhost:8501, paste your Groq key into the sidebar.

## Run the REST API

Set your key as an environment variable first (Windows CMD):
```cmd
set GROQ_API_KEY=your_key_here
uvicorn api:app --host 0.0.0.0 --port 8000
```
Open http://localhost:8000/docs for interactive Swagger docs.

(You can also skip the env var and pass `"api_key": "..."` in each
`/query` request body instead.)

### Endpoints
| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/query` | `{"question": "..."}` → NL→SQL→answer |
| GET | `/anomalies` | Anomaly flags (`?type=`, `?sla_hours=`) |
| GET | `/tickets/{ticket_id}` | Look up a ticket |
| GET | `/stats/summary` | Dataset overview |

### Example
```cmd
curl -X POST http://localhost:8000/query -H "Content-Type: application/json" -d "{\"question\": \"How many critical tickets are unresolved?\"}"
```
Returns `{"answer": "There are 31 critical tickets that are currently unresolved.", "sql": "...", ...}` — verified against this dataset.

## Run both at once

Open two terminals in this folder:
- Terminal 1: `uvicorn api:app --port 8000`
- Terminal 2: `streamlit run app.py`

## Known limitations
- LLM-generated SQL isn't guaranteed correct for very ambiguous questions;
  a one-shot self-repair retry handles most failures, and the generated
  SQL is always shown so you can verify it.
- SLA-breach detection uses the most recent `created_at` in the dataset as
  "now" by default (the CSV only spans Jan–Mar 2024), overridable via
  `?reference_time=`.
- Anomaly thresholds (mean ± k·stddev) are reasonable defaults, not tuned
  against ground truth.
- No authentication on the API — fine for local evaluation only.
