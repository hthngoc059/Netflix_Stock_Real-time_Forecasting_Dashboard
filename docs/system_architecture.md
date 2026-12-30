# System Architecture & Technical Design

## 1. Overview

This system implements an end-to-end distributed stock forecasting and real-time monitoring pipeline for Netflix (`NFLX`) using Apache Spark, Apache Kafka, Spark MLlib, Spark Structured Streaming, and Streamlit.

```mermaid
flowchart LR
    subgraph Batch["Batch Training Pipeline (Member 1 & 2)"]
        CSV["data/raw/NFLX.csv"] --> Clean["clean_data.py"]
        Clean --> FP1["feature_pipeline.py\n(build_features)"]
        FP1 --> Split["split_data.py\n(70/10/20 Chronological)"]
        Split --> Train["model_training.py\nhyperparameter_tuning.py\nensemble_hybrid.py"]
        Train --> Eval["backtesting.py\nfinal_test_evaluation.py"]
        Eval --> Model["models/best_model\n(Spark PipelineModel)"]
    end

    subgraph Streaming["Real-Time Streaming Pipeline (Member 3 & 4)"]
        YF["Yahoo Finance API\n(yfinance)"] --> Prod["producer.py\n(JSON Stream)"]
        Prod --> Kafka["Kafka Topic\n(nflx-stock-stream)"]
        Kafka --> Stream["spark_streaming.py\n(Structured Streaming)"]
        Cache["data/streaming_cache\n(Rolling 90d Window)"] <--> Stream
        FP1 --> Stream
        Model --> Stream
        Stream --> Alerts["alert_system.py"]
        Alerts --> Out["output/streaming_predictions\noutput/streaming_alerts\n(Parquet & JSON)"]
    end

    subgraph UI["Monitoring & Deployment (Member 5)"]
        Out --> Dash["Streamlit Dashboard\n(src/dashboard/app.py)"]
        Eval --> Dash
    end
```

## 2. Shared Feature Contract (Batch & Streaming Parity)

Both offline model training and real-time streaming inference call the exact same `build_features(df)` function in [feature_pipeline.py](file:///d:/sachdaylaptrinh/scalable%20and%20distributed%20computing%20tutorial/Netflix_Stock_Real-time_Forecasting_Dashboard/src/features/feature_pipeline.py):

1. **Price Features** (`price_features.py`): `Prev_Close`, `Log_Return`, `Intraday_Return`, `Overnight_Gap`, `Absolute_Return`.
2. **Technical Indicators** (`technical_indicators.py`): `SMA_5`, `SMA_10`, `SMA_20`, `Close_SMA_Ratio_5`, `Close_SMA_Ratio_10`, `Close_SMA_Ratio_20`, `RSI_14`, `STOCH_K_14`, `STOCH_D_3`, `Bollinger_Middle`, `Bollinger_Upper`, `Bollinger_Lower`.
3. **Volatility Features** (`volatility_features.py`): `Rolling_Volatility_5`, `Rolling_Volatility_21`.
4. **Volume Features** (`volume_features.py`): `Log_Volume`, `Volume_Ratio_20`.
5. **Lag Features** (`lag_features.py`): `Return_Lag_{1,2,3,5}`, `Absolute_Return_Lag_{1,2,3,5}`.

All 34 numerical features (excluding `Date`, `Target_Date`, `Dataset`, `Next_Day_Log_Return`, `Adj Close`) feed into the saved Spark MLlib `PipelineModel` (`VectorAssembler` -> `StandardScaler` -> `LinearRegression`).

## 3. Kafka Message Schema

Messages published by `src/streaming/producer.py` to `nflx-stock-stream` use `Ticker` as the partition key to preserve chronological order per symbol:

```json
{
  "Ticker": "NFLX",
  "Date": "2026-12-26",
  "Open": 89.50,
  "High": 91.20,
  "Low": 88.90,
  "Close": 90.75,
  "Adj Close": 90.75,
  "Volume": 12450000,
  "Event_Time": "2026-12-27T11:00:00Z",
  "Source": "yfinance_live"
}
```

## 4. Model Selection & Backtest Findings

- **Selected Model**: Tuned Linear Regression (`maxIter=200`, `regParam=0.1`, `elasticNetParam=0.0`, Experiment A - All 34 Features).
- **Test Evaluation**: `MAE=0.014843`, `MSE=0.000689`, `RMSE=0.026247`, `Directional_Accuracy=48.99%`.
- **4-Fold Expanding-Window Walk-Forward Backtest**: Overall `MAE=0.014924`, `RMSE=0.026385`, `Directional_Accuracy=46.46%` (vs. Zero-return baseline `MAE=0.014683`, `RMSE=0.026244`).
- **Return-to-Price Conversion**: $\widehat{\text{Close}}_{t+1} = \text{Close}_t \times e^{\widehat{r}_{t+1}}$.

## 5. Real-Time Alert Rules (`src/streaming/alert_system.py`)

| Rule Code | Condition | Default Severity |
|---|---|---|
| `SIGNIFICANT_PRICE_MOVE` | `\|Log_Return\| >= 0.025` | `HIGH` |
| `FORECAST_LARGE_MOVE` | `\|Predicted_Change_Pct\| >= 1.5%` | `MEDIUM` |
| `TREND_REVERSAL` | Predicted direction opposes significant daily return | `MEDIUM` |
| `BOLLINGER_BREAKOUT` | `Close > Bollinger_Upper` or `Close < Bollinger_Lower` | `HIGH` |
| `RSI_EXTREME` | `RSI_14 >= 70` or `RSI_14 <= 30` | `MEDIUM` |
| `VOLUME_ANOMALY` | `Volume_Ratio_20 >= 2.0` | `MEDIUM` |
| `VOLATILITY_SPIKE` | `Rolling_Volatility_5 >= 0.035` or `>= 1.5x Vol_21` | `HIGH` |

Severity escalates to `HIGH` whenever any high-priority rule triggers or 3+ alerts co-occur.

## 6. Performance Optimization Choices

- **Partition Tuning**: `spark.sql.shuffle.partitions` lowered from Spark's default `200` to `8` in `configs/spark_config.yaml`, avoiding tiny-task scheduling overhead on bounded daily stock windows.
- **Adaptive Query Execution**: `spark.sql.adaptive.enabled=true` dynamically coalesces post-shuffle partitions.
- **Single Model Load**: `PipelineModel.load()` runs once at driver startup and is reused across all micro-batches.
- **Native Catalyst Expressions**: `alert_system.py` and `feature_pipeline.py` use built-in Spark SQL expressions instead of Python UDFs, eliminating JVM-to-Python row serialization overhead.
- **Bounded Rolling State**: `streaming_cache` retains only the latest `90` trading days (`history_window_days`) to bound `build_features` window scans to constant time per micro-batch.
- **Fault Tolerance**: Structured Streaming checkpoints Kafka offsets to `checkpoints/streaming_predictions`, and `spark-streaming` pre-packages Kafka connector JARs inside `docker/Dockerfile.streaming` to avoid runtime Maven downloads.
