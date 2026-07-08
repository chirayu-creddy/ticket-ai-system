"""
Streamlit UI for the AI-Powered Support Ticket Analysis system.

Run with:
    streamlit run app.py

Paste your free Groq API key (https://console.groq.com) into the sidebar.
This UI shares all its logic with api.py via core.py.
"""
import pandas as pd
import streamlit as st

import core

st.set_page_config(page_title="Support Ticket AI Analyst", page_icon="🎫", layout="wide")


@st.cache_resource
def get_data():
    return core.load_data()


st.title("🎫 AI-Powered Support Ticket Analysis")

df, conn = get_data()
st.success("Loaded {} tickets from support_tickets.csv".format(len(df)), icon="✅")

with st.sidebar:
    st.header("Settings")
    api_key = st.text_input("Groq API key", type="password", help="Free key: https://console.groq.com")
    model = st.selectbox("Model", ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"])
    st.caption("Only the 'Ask a Question' tab needs the API key. Anomalies and Overview work without it.")
    st.divider()
    st.caption("A REST API with the same functionality is available separately — run `uvicorn api:app` (see README).")

tab_query, tab_anomalies, tab_overview = st.tabs(["💬 Ask a Question", "🚨 Anomalies", "📊 Overview"])

with tab_query:
    st.subheader("Ask a question about the ticket data")
    st.caption(
        "Examples: \"How many critical tickets are unresolved?\", "
        "\"Which agent has the lowest average customer rating?\", "
        "\"What's the average resolution time by category?\""
    )
    question = st.text_input("Your question", key="q_input", placeholder="e.g. How many tickets are Open?")
    if st.button("Ask", type="primary"):
        if not api_key:
            st.warning("Please enter your Groq API key in the sidebar first.")
        elif not question.strip():
            st.warning("Please type a question.")
        else:
            with st.spinner("Thinking..."):
                result = core.answer_question(conn, api_key, model, question)
            if result["error"]:
                st.error(result["error"])
                if result["sql"]:
                    with st.expander("Generated SQL (failed)"):
                        st.code(result["sql"], language="sql")
            else:
                st.markdown("**Answer:** {}".format(result["answer"]))
                with st.expander("Generated SQL & raw results"):
                    st.code(result["sql"], language="sql")
                    if result["rows"]:
                        st.dataframe(pd.DataFrame(result["rows"], columns=result["columns"]))
                    else:
                        st.write("No rows returned.")

with tab_anomalies:
    st.subheader("Detected anomalies")
    col1, col2 = st.columns(2)
    with col1:
        anomaly_type = st.selectbox("Type", ["All", "long_resolution", "sla_breach", "low_rated_agent"])
    with col2:
        sla_hours = st.number_input("SLA threshold (hours)", min_value=1, value=24)

    types = None if anomaly_type == "All" else [anomaly_type]
    results = core.detect_all(df, sla_hours=sla_hours, types=types)

    by_type = {}
    for a in results:
        by_type[a["type"]] = by_type.get(a["type"], 0) + 1

    m1, m2 = st.columns(2)
    m1.metric("Total anomalies", len(results))
    with m2:
        st.write("By type:")
        st.json(by_type)

    if results:
        st.dataframe(pd.DataFrame(results), height=400)
    else:
        st.info("No anomalies found for this filter.")

with tab_overview:
    st.subheader("Dataset overview")
    st.metric("Total tickets", len(df))
    c1, c2, c3 = st.columns(3)
    with c1:
        st.write("**By status**")
        st.bar_chart(df["status"].value_counts())
    with c2:
        st.write("**By priority**")
        st.bar_chart(df["priority"].value_counts())
    with c3:
        st.write("**By category**")
        st.bar_chart(df["category"].value_counts())
    avg_rating = df["customer_rating"].dropna().mean()
    st.metric("Average customer rating", round(avg_rating, 2) if pd.notna(avg_rating) else "N/A")

    st.divider()
    st.subheader("Look up a ticket")
    ticket_id = st.text_input("Ticket ID", placeholder="e.g. TKT-001")
    if st.button("Look up"):
        match = df[df["ticket_id"] == ticket_id]
        if match.empty:
            st.error("Ticket {} not found.".format(ticket_id))
        else:
            st.json(match.iloc[0].astype(str).to_dict())
