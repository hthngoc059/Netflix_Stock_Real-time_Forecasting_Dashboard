import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st


def render_price_forecast_chart(
    df: pd.DataFrame,
    show_sma: bool = True,
    show_bb: bool = True,
    show_alerts: bool = True,
) -> None:
    if df.empty:
        st.info("Waiting for streaming data from Kafka and Spark...")
        return

    plot_df = df.sort_values("Date").copy()
    plot_df["Prior_Forecast_For_Date"] = plot_df["Predicted_Close"].shift(1)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.74, 0.26],
        subplot_titles=("NFLX Price, Technical Bands & Forecast", "Trading Volume"),
    )

    fig.add_trace(
        go.Candlestick(
            x=plot_df["Date"],
            open=plot_df["Open"],
            high=plot_df["High"],
            low=plot_df["Low"],
            close=plot_df["Close"],
            name="Actual OHLC",
            increasing_line_color="#22c55e",
            decreasing_line_color="#ef4444",
        ),
        row=1,
        col=1,
    )

    if plot_df["Prior_Forecast_For_Date"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=plot_df["Date"],
                y=plot_df["Prior_Forecast_For_Date"],
                mode="lines+markers",
                name="Model Forecast (t-1 -> t)",
                line=dict(color="#38bdf8", width=2, dash="dot"),
                marker=dict(size=5),
            ),
            row=1,
            col=1,
        )

    latest_row = plot_df.iloc[-1]
    next_date = latest_row["Date"] + pd.tseries.offsets.BDay(1)
    fig.add_trace(
        go.Scatter(
            x=[latest_row["Date"], next_date],
            y=[latest_row["Close"], latest_row["Predicted_Close"]],
            mode="lines+markers",
            name="Next-Day Forecast",
            line=dict(color="#f59e0b", width=2.5, dash="dash"),
            marker=dict(size=[6, 11], symbol=["circle", "star"], color="#f59e0b"),
        ),
        row=1,
        col=1,
    )

    if show_sma:
        sma_styles = [
            ("SMA_5", "#a855f7", "SMA 5"),
            ("SMA_10", "#ec4899", "SMA 10"),
            ("SMA_20", "#eab308", "SMA 20"),
        ]
        for col_name, color, label in sma_styles:
            if col_name in plot_df.columns and plot_df[col_name].notna().any():
                fig.add_trace(
                    go.Scatter(
                        x=plot_df["Date"],
                        y=plot_df[col_name],
                        mode="lines",
                        name=label,
                        line=dict(color=color, width=1.4),
                        opacity=0.85,
                    ),
                    row=1,
                    col=1,
                )

    if show_bb and {"Bollinger_Upper", "Bollinger_Lower"}.issubset(plot_df.columns):
        fig.add_trace(
            go.Scatter(
                x=plot_df["Date"],
                y=plot_df["Bollinger_Upper"],
                mode="lines",
                name="Bollinger Upper",
                line=dict(color="rgba(148, 163, 184, 0.55)", width=1),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=plot_df["Date"],
                y=plot_df["Bollinger_Lower"],
                mode="lines",
                name="Bollinger Lower",
                line=dict(color="rgba(148, 163, 184, 0.55)", width=1),
                fill="tonexty",
                fillcolor="rgba(148, 163, 184, 0.12)",
            ),
            row=1,
            col=1,
        )

    if show_alerts and "Alert_Flag" in plot_df.columns:
        alert_rows = plot_df[plot_df["Alert_Flag"] == True]  # noqa: E712
        if not alert_rows.empty:
            fig.add_trace(
                go.Scatter(
                    x=alert_rows["Date"],
                    y=alert_rows["High"] * 1.01,
                    mode="markers",
                    name="Alert Triggered",
                    marker=dict(symbol="triangle-down", size=10, color="#f97316"),
                    text=alert_rows.get("Alert_Types", ""),
                    hovertemplate="Date: %{x}<br>Alerts: %{text}<extra></extra>",
                ),
                row=1,
                col=1,
            )

    vol_colors = [
        "#22c55e" if close >= open_ else "#ef4444"
        for close, open_ in zip(plot_df["Close"], plot_df["Open"])
    ]
    fig.add_trace(
        go.Bar(
            x=plot_df["Date"],
            y=plot_df["Volume"],
            name="Volume",
            marker_color=vol_colors,
            opacity=0.75,
        ),
        row=2,
        col=1,
    )

    fig.update_layout(
        template="plotly_dark",
        height=640,
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=55, b=20),
    )
    fig.update_yaxes(title_text="Price (USD)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    st.plotly_chart(fig, use_container_width=True)


def render_oscillators_chart(df: pd.DataFrame) -> None:
    if df.empty or "RSI_14" not in df.columns:
        return

    plot_df = df.sort_values("Date")
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        subplot_titles=("RSI (14)", "Stochastic Oscillator (%K / %D)"),
    )

    fig.add_trace(
        go.Scatter(x=plot_df["Date"], y=plot_df["RSI_14"], mode="lines", name="RSI 14", line=dict(color="#38bdf8", width=2)),
        row=1,
        col=1,
    )
    fig.add_hline(y=70, line_dash="dash", line_color="#ef4444", row=1, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="#22c55e", row=1, col=1)

    if "STOCH_K_14" in plot_df.columns:
        fig.add_trace(
            go.Scatter(x=plot_df["Date"], y=plot_df["STOCH_K_14"], mode="lines", name="STOCH %K (14)", line=dict(color="#f59e0b", width=1.8)),
            row=2,
            col=1,
        )
    if "STOCH_D_3" in plot_df.columns:
        fig.add_trace(
            go.Scatter(x=plot_df["Date"], y=plot_df["STOCH_D_3"], mode="lines", name="STOCH %D (3)", line=dict(color="#a855f7", width=1.8)),
            row=2,
            col=1,
        )
    fig.add_hline(y=80, line_dash="dot", line_color="#ef4444", row=2, col=1)
    fig.add_hline(y=20, line_dash="dot", line_color="#22c55e", row=2, col=1)

    fig.update_layout(
        template="plotly_dark",
        height=420,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)
