import os
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard.components.alert_panel import render_alert_panel
from src.dashboard.components.metrics_panel import render_metrics_panel
from src.dashboard.components.price_chart import render_oscillators_chart, render_price_forecast_chart
from src.dashboard.data_loader import (
    load_evaluation_summary,
    load_historical_prices,
    load_model_metadata,
    load_streaming_alerts,
    load_streaming_predictions,
)

st.set_page_config(
    page_title="Netflix Real-Time Stock Forecasting Dashboard",
    page_icon="📈",
    layout="wide",
)

st.title("Netflix (NFLX) Real-Time Stock Forecasting & Alert Dashboard")
st.caption("Kafka + Spark Structured Streaming + Spark MLlib PipelineModel")

with st.sidebar:
    st.header("Stream & Chart Controls")
    default_refresh = int(os.getenv("DASHBOARD_REFRESH_SECONDS", "5"))
    auto_refresh = st.checkbox("Auto-refresh stream", value=True)
    refresh_seconds = st.slider("Refresh interval (seconds)", min_value=2, max_value=30, value=default_refresh)
    lookback_days = st.slider("Chart window (trading days)", min_value=20, max_value=120, value=60)
    show_sma = st.checkbox("Show SMA (5 / 10 / 20)", value=True)
    show_bb = st.checkbox("Show Bollinger Bands", value=True)
    show_alerts = st.checkbox("Show Alert Markers", value=True)
    if st.button("Refresh Now"):
        st.rerun()

predictions_df = load_streaming_predictions(latest_per_date=True)
alerts_df = load_streaming_alerts()
metadata = load_model_metadata()
eval_data = load_evaluation_summary()

if not predictions_df.empty:
    latest = predictions_df.iloc[-1]
    prev_close = predictions_df.iloc[-2]["Close"] if len(predictions_df) >= 2 else latest["Open"]
    day_delta = latest["Close"] - prev_close
    day_delta_pct = (day_delta / prev_close * 100.0) if prev_close else 0.0

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        f"Latest Close ({latest['Date'].strftime('%Y-%m-%d')})",
        f"${latest['Close']:.2f}",
        f"{day_delta:+.2f} ({day_delta_pct:+.2f}%)",
    )
    k2.metric(
        "Predicted Next Close",
        f"${latest['Predicted_Close']:.2f}",
        f"{latest['Predicted_Change_Pct']:+.2f}% ({latest['Predicted_Direction']})",
    )
    k3.metric("RSI (14)", f"{latest['RSI_14']:.1f}" if pd.notna(latest.get("RSI_14")) else "N/A")
    k4.metric("Active Alerts", str(len(alerts_df)), latest.get("Alert_Severity", "NONE"))
    k5.metric("Streamed Trading Days", str(len(predictions_df)), str(latest.get("Source", "kafka")))
else:
    st.warning("No streaming predictions detected in `output/streaming_predictions/` yet. Showing historical & model evaluation views while pipeline warms up.")

tab_live, tab_alerts, tab_eval, tab_arch = st.tabs([
    "Live Forecast & Technicals",
    "Real-Time Alerts",
    "Model Performance & Backtesting",
    "Architecture & Metadata",
])

with tab_live:
    if not predictions_df.empty:
        window_df = predictions_df.tail(lookback_days)
        render_price_forecast_chart(window_df, show_sma=show_sma, show_bb=show_bb, show_alerts=show_alerts)
        render_oscillators_chart(window_df)

        st.subheader("Latest Streaming Predictions")
        table_cols = [
            c for c in [
                "Date", "Open", "High", "Low", "Close", "Volume",
                "Predicted_Close", "Predicted_Change_Pct", "Predicted_Direction",
                "RSI_14", "SMA_5", "SMA_20", "Alert_Severity", "Source", "Event_Time",
            ]
            if c in window_df.columns
        ]
        st.dataframe(window_df[table_cols].sort_values("Date", ascending=False), use_container_width=True, hide_index=True)
    else:
        hist_df = load_historical_prices()
        if not hist_df.empty:
            st.subheader("Historical Reference Data (`data/raw/NFLX.csv`)")
            st.line_chart(hist_df.set_index("Date")["Close"].tail(180))

with tab_alerts:
    render_alert_panel(alerts_df)

with tab_eval:
    render_metrics_panel(eval_data, metadata)

with tab_arch:
    st.subheader("End-to-End Distributed Architecture")
    st.markdown(
        """
        1. **Ingestion (Member 3)**: `producer.py` fetches NFLX OHLCV quotes via Yahoo Finance (`yfinance`) and publishes standardized JSON messages to Kafka topic `nflx-stock-stream`.
        2. **Feature Sharing (Member 1)**: `src/features/feature_pipeline.py` (`build_features`) computes identical technical indicators, volatility, volume, and lag features for both batch training and streaming inference.
        3. **Real-Time Inference & Alerts (Member 4)**: `spark_streaming.py` reads Kafka micro-batches, updates the bounded rolling history cache, applies the saved Spark MLlib `PipelineModel` (`models/best_model`), triggers `alert_system.py` anomaly rules, and persists outputs in Parquet and JSON.
        4. **Monitoring & Deployment (Member 5)**: Streamlit dashboard visualizes real-time candles, next-day forecasts, alerts, and historical model backtests inside an integrated Docker Compose stack.
        """
    )
    if metadata:
        st.subheader("Model Metadata (`models/model_metadata.json`)")
        st.json(metadata)

if auto_refresh:
    time.sleep(refresh_seconds)
    st.rerun()
