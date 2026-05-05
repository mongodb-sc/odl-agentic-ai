"""
SampleStore Incident & Readiness Agent — Streamlit UI.

Layout:
  Left column:  Chat interface (agent placeholder)
  Right column: Live Health Panel (reads directly from ODL)
"""

import sys
from pathlib import Path

# Ensure project root is on path for absolute imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
import pandas as pd

from backend.dashboard_data import (
    get_global_health_summary,
    get_store_list,
    get_store_health_history,
    get_recent_transactions,
)
from backend.agent import get_agent

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="SampleStore Agent",
    page_icon="🏪",
    layout="wide",
)

st.title("🏪 SampleStore Incident & Readiness Agent")

# ---------------------------------------------------------------------------
# Layout: two columns
# ---------------------------------------------------------------------------

col_chat, col_health = st.columns([1, 1], gap="large")

# ===========================================================================
# LEFT COLUMN: Chat Agent
# ===========================================================================

with col_chat:
    st.header("💬 Agent Chat")

    # Session state for chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Input at the top
    prompt = st.chat_input("Ask about store health, incidents, transactions...")

    # Scrollable history below
    chat_container = st.container(height=550)

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})

        with chat_container:
            for msg in st.session_state.messages[:-1]:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        agent = get_agent()
                        from langchain_core.messages import HumanMessage, AIMessage
                        lc_messages = []
                        for msg in st.session_state.messages:
                            if msg["role"] == "user":
                                lc_messages.append(HumanMessage(content=msg["content"]))
                            elif msg["role"] == "assistant":
                                lc_messages.append(AIMessage(content=msg["content"]))

                        result = agent.invoke({"messages": lc_messages})
                        response = result["messages"][-1].content
                    except Exception as e:
                        response = f"Agent error: {e}"

                st.markdown(response)

        st.session_state.messages.append({"role": "assistant", "content": response})

    else:
        with chat_container:
            for msg in st.session_state.messages:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])



# ===========================================================================
# RIGHT COLUMN: Live Health Panel
# ===========================================================================

with col_health:
    st.header("📊 Live Health Panel")

    # --- Panel 1: Global Health Snapshot ---
    with st.spinner("Loading health data..."):
        health = get_global_health_summary()

    # Big metrics row
    m1, m2, m3 = st.columns(3)
    m1.metric("🔴 Unhealthy Stores", health["unhealthy_stores"])
    m2.metric("💰 Revenue at Risk (1h)", f"IDR {health['revenue_at_risk']:,.0f}")
    m3.metric("🚨 Open Incidents", health["open_incidents"])

    # Store health table
    st.subheader("Store Health Overview")
    if health["store_details"]:
        df_stores = pd.DataFrame(health["store_details"])
        st.dataframe(
            df_stores.drop(columns=["region"]),
            width="stretch",
            hide_index=True,
            column_config={
                "store": st.column_config.TextColumn("Store", width="medium"),
                "type": st.column_config.TextColumn("Type", width="small"),
                "tier": st.column_config.TextColumn("Tier", width="small"),
                "terminals": st.column_config.TextColumn("🟢/Total", width="small"),
                "terminal_status": st.column_config.TextColumn("Status", width="small"),
                "txn_success_rate": st.column_config.TextColumn("Txn%", width="small"),
            },
        )
    else:
        st.info("No health data available. Run seed_data.py first.")

    st.divider()

    # --- Panel 2: Store Drill-down ---
    st.subheader("🔎 Store Drill-down")

    stores = get_store_list()
    if stores:
        store_options = {
            f"{s['name']} ({s.get('store_type', '').replace('_', ' ').title()}, {s.get('tier', '').capitalize()})": s["_id"]
            for s in stores
        }
        selected_store_name = st.selectbox(
            "Select a store",
            options=list(store_options.keys()),
        )
        selected_store_id = store_options[selected_store_name]

        # Health history line chart
        history = get_store_health_history(selected_store_id, periods=30)
        if history:
            df_history = pd.DataFrame(history)
            df_history["timestamp"] = pd.to_datetime(df_history["timestamp"])
            df_history = df_history.set_index("timestamp")

            st.caption("Transaction Success Rate (last 30 snapshots)")
            st.line_chart(
                df_history[["avg_transaction_success_rate"]],
                width="stretch",
            )

            st.caption("Response Time (ms)")
            st.line_chart(
                df_history[["avg_response_time_ms"]],
                width="stretch",
            )
        else:
            st.info("No health history for this store.")

        # Recent transactions table
        st.caption("Recent Transactions")
        txns = get_recent_transactions(selected_store_id, limit=10)
        if txns:
            df_txns = pd.DataFrame(txns)
            df_txns["timestamp"] = pd.to_datetime(df_txns["timestamp"]).dt.strftime(
                "%H:%M:%S"
            )
            df_txns["amount"] = df_txns["amount"].apply(
                lambda x: f"IDR {x:,.0f}"
            )
            st.dataframe(
                df_txns,
                width="stretch",
                hide_index=True,
                column_config={
                    "timestamp": "Time",
                    "amount": "Amount",
                    "payment_method": "Method",
                    "status": "Status",
                    "terminal_model": "Terminal",
                },
            )
        else:
            st.info("No recent transactions for this store.")
    else:
        st.warning("No stores found. Run seed_data.py first.")
