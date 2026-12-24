# MODEL HANDOVER DOCUMENTATION

### 1. Overview

This document describes the trained machine learning model developed and provides instructions for integrating it into the real-time prediction pipeline.

The selected model is a Spark MLlib Linear Regression model trained to predict the next trading day's Netflix stock log return.

**Model Information:**

| Property | Value |
|---|---|
| Model Name | Tuned Linear Regression |
| Experiment | A – All Features |
| Algorithm | Linear Regression |
| Target Variable | `Next_Day_Log_Return` |
| Number of Features | 34 |
| Maximum Iterations | 200 |
| Regularization Parameter | 0.1 |
| ElasticNet Parameter | 0.0 |
| Feature Scaler | StandardScaler |
| Model Format | Spark ML PipelineModel |

### 2. Model Files and Locations

| File / Directory | Description |
|---|---|
| `models/best_model/` | Trained Spark ML PipelineModel |
| `models/model_metadata.json` | Model configuration and feature information |
| `output/final_test_metrics.csv` | Final test evaluation metrics |
| `output/final_test_predictions.parquet` | Test predictions |
| `output/backtesting_results.csv/` | Walk-forward backtesting metrics |
| `output/backtesting_predictions.parquet/` | Backtesting predictions |

**Model Path inside Docker:**

```text
/app/models/best_model
```

**Metadata Path:**

```text
/app/models/model_metadata.json
```

**Important:** The saved PipelineModel already includes the VectorAssembler, StandardScaler, and Linear Regression stages. Do not manually standardize the input features before calling `transform()`.

### 3. Required Input Features

The model requires exactly 34 numerical input features.

| No. | Feature |
|---:|---|
| 1 | `Open` |
| 2 | `High` |
| 3 | `Low` |
| 4 | `Close` |
| 5 | `Volume` |
| 6 | `Prev_Close` |
| 7 | `Log_Return` |
| 8 | `Intraday_Return` |
| 9 | `Overnight_Gap` |
| 10 | `Absolute_Return` |
| 11 | `SMA_5` |
| 12 | `SMA_10` |
| 13 | `SMA_20` |
| 14 | `Close_SMA_Ratio_5` |
| 15 | `Close_SMA_Ratio_10` |
| 16 | `Close_SMA_Ratio_20` |
| 17 | `RSI_14` |
| 18 | `STOCH_K_14` |
| 19 | `STOCH_D_3` |
| 20 | `Bollinger_Middle` |
| 21 | `Bollinger_Upper` |
| 22 | `Bollinger_Lower` |
| 23 | `Rolling_Volatility_5` |
| 24 | `Rolling_Volatility_21` |
| 25 | `Log_Volume` |
| 26 | `Volume_Ratio_20` |
| 27 | `Return_Lag_1` |
| 28 | `Absolute_Return_Lag_1` |
| 29 | `Return_Lag_2` |
| 30 | `Absolute_Return_Lag_2` |
| 31 | `Return_Lag_3` |
| 32 | `Absolute_Return_Lag_3` |
| 33 | `Return_Lag_5` |
| 34 | `Absolute_Return_Lag_5` |

The input DataFrame must contain all 34 features with the same definitions and units used during model training.

Feature calculations must be consistent with the feature engineering pipeline.

### 4. Loading the Saved Model

Use the following code to load the model:

```python
from pyspark.ml import PipelineModel

MODEL_PATH = "/app/models/best_model"

model = PipelineModel.load(MODEL_PATH)

print("Model loaded successfully!")
```

The model should be loaded once when the Spark application starts and reused for subsequent micro-batches.

### 5. Loading Model Metadata

The metadata file provides the feature list and model configuration.

```python
import json

METADATA_PATH = "/app/models/model_metadata.json"

with open(METADATA_PATH, "r") as file:
    metadata = json.load(file)

FEATURES = metadata["features"]
TARGET = metadata["target"]
PREDICTION_COLUMN = metadata["prediction_column"]

print("Number of features:", len(FEATURES))
```

Always use the metadata feature list to select the required input columns.

### 6. Generating Predictions

After receiving and preprocessing stock data from Kafka, we should create a Spark DataFrame containing the required 34 features.

```python
# Select the exact model input columns
model_input = feature_df.select(*FEATURES)

# Generate predictions
predictions = model.transform(model_input)

predictions.select("prediction").show()
```

The prediction output represents the estimated next-day log return.

Do not include `Next_Day_Log_Return` in the streaming model input.

The pipeline automatically applies the previously fitted feature assembly and scaling transformations.

### 7. Converting Predicted Return into Stock Price

The model predicts `Next_Day_Log_Return`.

To convert the predicted log return into the next trading day's closing price:

$$
\widehat{Close}_{t+1}
=
Close_t \times e^{\widehat{r}_{t+1}}
$$

Where:

- `Close_t`: Current day's closing price.
- `prediction`: Predicted next-day log return.
- `Predicted_Close`: Estimated next trading day's closing price.

PySpark example:

```python
from pyspark.sql import functions as F

predictions = predictions.withColumn(
    "Predicted_Close",
    F.col("Close") * F.exp(F.col("prediction"))
)
```

This calculation assumes that `Close` and `Log_Return` use the same price basis as in the training data.

The prediction refers to the next trading day, not necessarily the next calendar day.

### 8. Integration with Kafka and Spark Structured Streaming

The recommended integration workflow is:

1. Receive real-time stock data from Kafka.
2. Parse incoming messages into a structured Spark DataFrame.
3. Calculate the required technical indicators and lag features.
4. Validate that all 34 model features are available.
5. Load the saved Spark ML PipelineModel.
6. Generate next-day log return predictions.
7. Convert predicted returns into estimated closing prices.
8. Publish prediction results to the designated Kafka topic or output storage.
9. Forward prediction information to the Streamlit dashboard.

**Important Integration Considerations:**

- Feature calculation logic must be consistent with Member 1's training pipeline.
- Rolling indicators and lag features require historical observations.
- Maintain sufficient state or historical data across streaming micro-batches.
- Do not generate predictions when required features are missing or null.
- Preserve the chronological order of stock observations.
- Use the same data types and feature definitions as the training dataset.
- Load the model once rather than reloading it for every record.
- Handle market holidays and weekends using trading dates.

### 9. Model Evaluation Results

The selected model was evaluated using a chronological train-validation-test split and expanding-window walk-forward backtesting.

**Final Test Evaluation:**

| Metric | Result |
|---|---:|
| MAE | 0.014843 |
| MSE | 0.000689 |
| RMSE | 0.026247 |
| Directional Accuracy | 48.99% |

**Overall Walk-Forward Backtesting:**

| Metric | Linear Regression | Zero-return Baseline |
|---|---:|---:|
| MAE | 0.014924 | 0.014683 |
| MSE | 0.000696 | 0.000689 |
| RMSE | 0.026385 | 0.026244 |
| Directional Accuracy | 46.46% | N/A |

The model did not consistently outperform the zero-return baseline. These results should be interpreted as an important limitation of the current forecasting approach.

Linear Regression was retained because it achieved the best validation RMSE among the evaluated candidates and provides a reusable Spark ML Pipeline for integration.


