import pandas as pd
import plotly.express as px
import streamlit as st


def render_alert_panel(alerts_df: pd.DataFrame) -> None:
    if alerts_df.empty:
        st.success("No real-time anomaly alerts triggered yet.")
        return

    high_count = int((alerts_df["Alert_Severity"] == "HIGH").sum()) if "Alert_Severity" in alerts_df.columns else 0
    med_count = int((alerts_df["Alert_Severity"] == "MEDIUM").sum()) if "Alert_Severity" in alerts_df.columns else 0
    latest_date = alerts_df["Date"].max().strftime("%Y-%m-%d")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Alert Events", len(alerts_df))
    c2.metric("HIGH Severity", high_count)
    c3.metric("MEDIUM Severity", med_count)
    c4.metric("Latest Alert Date", latest_date)

    severities = sorted(alerts_df["Alert_Severity"].dropna().unique().tolist())
    selected_sev = st.multiselect("Filter by Severity", severities, default=severities)
    filtered = alerts_df[alerts_df["Alert_Severity"].isin(selected_sev)] if selected_sev else alerts_df

    if "Alert_Types" in filtered.columns and not filtered.empty:
        exploded = (
            filtered.assign(Alert_Type=filtered["Alert_Types"].fillna("").str.split(","))
            .explode("Alert_Type")
        )
        exploded = exploded[exploded["Alert_Type"] != ""]
        if not exploded.empty:
            counts = exploded.groupby(["Alert_Type", "Alert_Severity"]).size().reset_index(name="Count")
            fig = px.bar(
                counts,
                x="Alert_Type",
                y="Count",
                color="Alert_Severity",
                color_discrete_map={"HIGH": "#ef4444", "MEDIUM": "#f59e0b", "LOW": "#38bdf8"},
                title="Triggered Alert Frequency by Rule Type",
                template="plotly_dark",
                height=300,
            )
            st.plotly_chart(fig, use_container_width=True)

    display_cols = [
        c for c in [
            "Date",
            "Close",
            "Predicted_Close",
            "Predicted_Change_Pct",
            "Alert_Severity",
            "Alert_Types",
            "Alert_Message",
            "Event_Time",
        ]
        if c in filtered.columns
    ]
    st.dataframe(filtered[display_cols], use_container_width=True, hide_index=True)
