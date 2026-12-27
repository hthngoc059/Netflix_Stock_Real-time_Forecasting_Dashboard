from typing import Any, Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


def render_metrics_panel(eval_data: Dict[str, pd.DataFrame], metadata: Dict[str, Any]) -> None:
    if metadata:
        st.subheader("Selected Production Model")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Model", metadata.get("model_name", "N/A"))
        c2.metric("Feature Set", metadata.get("experiment", "N/A"))
        c3.metric("Features", str(metadata.get("feature_count", "N/A")))
        c4.metric("L2 Reg (regParam)", str(metadata.get("regParam", "N/A")))

    test_metrics = eval_data.get("final_test_metrics", pd.DataFrame())
    if not test_metrics.empty:
        row = test_metrics.iloc[0]
        st.subheader("Final Test Set Evaluation")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("MAE", f"{row['MAE']:.6f}")
        m2.metric("MSE", f"{row['MSE']:.6f}")
        m3.metric("RMSE", f"{row['RMSE']:.6f}")
        m4.metric("Directional Accuracy", f"{row['Directional_Accuracy'] * 100:.2f}%")

    test_preds = eval_data.get("final_test_predictions", pd.DataFrame())
    if not test_preds.empty and {"Actual_Next_Close", "Predicted_Next_Close"}.issubset(test_preds.columns):
        st.subheader("Test Set: Actual vs Predicted Next-Day Close")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=test_preds["Target_Date"],
            y=test_preds["Actual_Next_Close"],
            mode="lines",
            name="Actual Close",
            line=dict(color="#22c55e", width=2),
        ))
        fig.add_trace(go.Scatter(
            x=test_preds["Target_Date"],
            y=test_preds["Predicted_Next_Close"],
            mode="lines",
            name="Predicted Close",
            line=dict(color="#38bdf8", width=1.8, dash="dot"),
        ))
        fig.update_layout(template="plotly_dark", height=360, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Experiment Comparison (Validation Set)")
    exp_frames = []
    for label, key in [
        ("Exp A (All 34 Features)", "exp_a_comparison"),
        ("Exp B (Reduced 31 Features)", "exp_b_comparison"),
        ("Exp C (Return & Momentum 20)", "exp_c_comparison"),
    ]:
        df = eval_data.get(key, pd.DataFrame())
        if not df.empty:
            tagged = df.copy()
            tagged["Experiment"] = label
            exp_frames.append(tagged)

    if exp_frames:
        all_exp = pd.concat(exp_frames, ignore_index=True)
        col_left, col_right = st.columns(2)
        with col_left:
            fig_rmse = px.bar(
                all_exp,
                x="Model",
                y="RMSE",
                color="Experiment",
                barmode="group",
                title="Validation RMSE by Model & Feature Set",
                template="plotly_dark",
            )
            st.plotly_chart(fig_rmse, use_container_width=True)
        with col_right:
            fig_da = px.bar(
                all_exp,
                x="Model",
                y="Directional_Accuracy",
                color="Experiment",
                barmode="group",
                title="Validation Directional Accuracy",
                template="plotly_dark",
            )
            st.plotly_chart(fig_da, use_container_width=True)
        st.dataframe(all_exp[["Experiment", "Model", "MAE", "MSE", "RMSE", "Directional_Accuracy"]], use_container_width=True)

    ensemble_df = eval_data.get("ensemble_hybrid_results", pd.DataFrame())
    if not ensemble_df.empty:
        st.subheader("Ensemble & Hybrid Experiments (Validation)")
        st.dataframe(ensemble_df.sort_values("RMSE"), use_container_width=True)

    backtest_df = eval_data.get("backtesting_results", pd.DataFrame())
    if not backtest_df.empty:
        st.subheader("Expanding-Window Walk-Forward Backtesting (4 Chronological Folds)")
        bt_sorted = backtest_df.sort_values("Fold")
        fig_bt = go.Figure()
        fig_bt.add_trace(go.Bar(x=bt_sorted["Fold"].astype(str), y=bt_sorted["RMSE"], name="Linear Regression RMSE", marker_color="#38bdf8"))
        fig_bt.add_trace(go.Bar(x=bt_sorted["Fold"].astype(str), y=bt_sorted["Baseline_RMSE"], name="Zero-Return Baseline RMSE", marker_color="#94a3b8"))
        fig_bt.update_layout(
            barmode="group",
            template="plotly_dark",
            height=340,
            xaxis_title="Chronological Fold",
            yaxis_title="RMSE",
        )
        st.plotly_chart(fig_bt, use_container_width=True)
        st.dataframe(bt_sorted, use_container_width=True)
