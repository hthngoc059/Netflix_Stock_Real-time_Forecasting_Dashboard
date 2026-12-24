"""
FINAL MODEL TRAINING AND TEST EVALUATION
========================================

Purpose:
    Train the selected regression model using both the training
    and validation datasets, then evaluate its performance
    on the test dataset.

Selected model:
    Linear Regression

Selected hyperparameters:
    maxIter = 200
    regParam = 0.1
    elasticNetParam = 0.0

Feature set:
    Experiment A - All Features (34 features).

Training strategy:
    1. Combine Training and Validation datasets.
    2. Fit the complete ML Pipeline on the combined data.
    3. Transform the Test dataset.
    4. Calculate regression and directional metrics.

Evaluation metrics:
    MAE, MSE, RMSE, Directional Accuracy.

Saved outputs:
    - /app/models/best_model
    - /app/output/final_test_predictions.parquet
    - /app/output/final_test_metrics.csv

Important:
    The test dataset is not used to fit the model.
    It is used for final performance evaluation.

    Test results should be interpreted honestly, especially
    when the model performs similarly to the zero-return baseline.
"""

import os
import json

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import NumericType

from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator


# 1. INITIALIZE SPARK
spark = (
    SparkSession.builder
    .appName("Netflix_Final_Test_Evaluation")
    .master("local[*]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


# 2. LOAD SPLIT DATA
#
# The dataset has already been divided chronologically into:
# - Training: 70%
# - Validation: 10%
# - Testing: 20%
#
# The split is temporal rather than random to preserve the chronological order of stock market observations.
#
# Training and Validation are combined because the selected
# hyperparameters have already been determined using Validation.
#
# The Test dataset remains separate and is not used for training.

input_path = "/app/data/processed/split_data.parquet"

df = spark.read.parquet(input_path)

train_df = df.filter(
    F.col("Dataset") == "train"
)

validation_df = df.filter(
    F.col("Dataset") == "validation"
)

test_df = df.filter(
    F.col("Dataset") == "test"
)

# Combine training and validation data
train_validation_df = train_df.unionByName(validation_df)

print("\n======FINAL DATA INFORMATION======")
print("Training rows:", train_df.count())
print("Validation rows:", validation_df.count())
print("Combined training rows:", train_validation_df.count())
print("Test rows:", test_df.count())


# 3. DEFINE FEATURES AND TARGET
#
# Target:
#     Next_Day_Log_Return
#
# Features:
#     Numerical variables generated during the preprocessing
#     and feature engineering stages.
#
# Excluded columns:
#     Date, Target_Date:
#         Used for chronological tracking, not model input.
#
#     Dataset:
#         Identifies the data split, not a predictive feature.
#
#     Next_Day_Log_Return:
#         Target variable; must never be included as an input.
#
#     Adj Close:
#         Excluded because it duplicates the Close column
#         in the current dataset.
#
# The resulting feature set should contain 34 features corresponding to Experiment A.

target_col = "Next_Day_Log_Return"

excluded_cols = [
    "Date",
    "Target_Date",
    "Dataset",
    target_col,
    "Adj Close"
]

feature_cols = [
    field.name
    for field in df.schema.fields
    if isinstance(field.dataType, NumericType)
    and field.name not in excluded_cols
]

print("\n======FEATURE INFORMATION======")
print("Number of features:", len(feature_cols))
print("Features:", feature_cols)

if len(feature_cols) != 34:
    raise ValueError(
        f"Expected 34 features for Experiment A, "
        f"but found {len(feature_cols)}."
    )

if "Next_Day_Log_Return" in feature_cols:
    raise ValueError("Target leakage detected!")

print("\nExperiment A - All Features confirmed.")

# Select features and target
training_data = train_validation_df.select(
    *feature_cols,
    target_col
)

test_data = test_df.select(
    "Date",
    "Target_Date",
    *feature_cols,
    target_col
)


# 4. BUILD THE SELECTED MODEL
#
# The selected model is Linear Regression based on the validation hyperparameter tuning results.
#
# Pipeline stages:
#
# 1. VectorAssembler:
#    Combines all 34 input features into one feature vector.
#
# 2. StandardScaler:
#    Standardizes the feature vector using the training data.
#    This is useful because the features have different scales.
#
# 3. LinearRegression:
#    Learns a linear relationship between the input features and Next_Day_Log_Return.
#
# Hyperparameters:
#    maxIter = 200:
#        Maximum number of optimization iterations.
#
#    regParam = 0.1:
#        L2 regularization strength (Ridge Regression).
#
#    elasticNetParam = 0.0:
#        Uses L2 regularization rather than L1 regularization.
#
# All pipeline stages are fitted using Training + Validation.

assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol="features_raw"
)

scaler = StandardScaler(
    inputCol="features_raw",
    outputCol="features",
    withStd=True,
    withMean=True
)

lr = LinearRegression(
    featuresCol="features",
    labelCol=target_col,
    predictionCol="prediction",
    maxIter=200,
    regParam=0.1,
    elasticNetParam=0.0
)

final_pipeline = Pipeline(
    stages=[
        assembler,
        scaler,
        lr
    ]
)


# 5. TRAIN FINAL MODEL
final_model = final_pipeline.fit(training_data)


# 6. EVALUATE ON TEST SET
print("\n======FINAL TEST EVALUATION======")

test_predictions = final_model.transform(test_data)

if test_predictions.count() != test_data.count():
    raise ValueError("Prediction count does not match test data count.")

# DIRECTIONAL PREDICTION ANALYSIS
#
# Besides regression errors, this analysis investigates
# whether the model correctly predicts the direction
# of the next-day stock return.
#
# Positive:
#     Actual or predicted return > 0.
#
# Negative:
#     Actual or predicted return < 0.
#
# Zero:
#     Actual or predicted return = 0.
#
# The confusion-style table helps identify:
# - Correct positive predictions.
# - Correct negative predictions.
# - False positive predictions.
# - False negative predictions.
#
# This analysis is complementary to the regression metrics.

print("\nDirectional Prediction Analysis:")

direction_analysis = (
    test_predictions
    .withColumn(
        "Actual_Direction",
        F.when(F.col(target_col) > 0, "Positive")
         .when(F.col(target_col) < 0, "Negative")
         .otherwise("Zero")
    )
    .withColumn(
        "Predicted_Direction",
        F.when(F.col("prediction") > 0, "Positive")
         .when(F.col("prediction") < 0, "Negative")
         .otherwise("Zero")
    )
)

print("\nActual Direction Distribution:")
(
    direction_analysis
    .groupBy("Actual_Direction")
    .count()
    .orderBy("Actual_Direction")
    .show()
)

print("\nPredicted Direction Distribution:")
(
    direction_analysis
    .groupBy("Predicted_Direction")
    .count()
    .orderBy("Predicted_Direction")
    .show()
)

print("\nActual vs Predicted Direction:")
(
    direction_analysis
    .groupBy(
        "Actual_Direction",
        "Predicted_Direction"
    )
    .count()
    .orderBy(
        "Actual_Direction",
        "Predicted_Direction"
    )
    .show()
)

print("\nPrediction Statistics:")
test_predictions.select(
    F.min("prediction").alias("Min_Prediction"),
    F.max("prediction").alias("Max_Prediction"),
    F.avg("prediction").alias("Mean_Prediction"),
    F.stddev("prediction").alias("Std_Prediction")
).show()


evaluator_mae = RegressionEvaluator(
    labelCol=target_col,
    predictionCol="prediction",
    metricName="mae"
)

evaluator_mse = RegressionEvaluator(
    labelCol=target_col,
    predictionCol="prediction",
    metricName="mse"
)

evaluator_rmse = RegressionEvaluator(
    labelCol=target_col,
    predictionCol="prediction",
    metricName="rmse"
)

mae = evaluator_mae.evaluate(test_predictions)
mse = evaluator_mse.evaluate(test_predictions)
rmse = evaluator_rmse.evaluate(test_predictions)

# Directional Accuracy
# Predictions equal to zero are counted as incorrect when the actual return is non-zero.

directional_accuracy = (
    test_predictions
    .filter(F.col(target_col) != 0)
    .select(
        F.avg(
            F.when(
                (
                    (F.col(target_col) > 0)
                    & (F.col("prediction") > 0)
                )
                |
                (
                    (F.col(target_col) < 0)
                    & (F.col("prediction") < 0)
                ),
                1.0
            ).otherwise(0.0)
        ).alias("Directional_Accuracy")
    )
    .first()["Directional_Accuracy"]
)

print("Model: Tuned Linear Regression")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("Directional Accuracy:", directional_accuracy)


# 7. SAVE FINAL MODEL
model_path = "/app/models/best_model"

final_model.write().overwrite().save(model_path)

print("\nFinal model saved:", model_path)

# Save model metadata for downstream integration.
metadata = {
    "model_name": "Tuned Linear Regression",
    "experiment": "A - All Features",
    "target": "Next_Day_Log_Return",
    "feature_count": len(feature_cols),
    "features": feature_cols,
    "maxIter": 200,
    "regParam": 0.1,
    "elasticNetParam": 0.0,
    "scaler": {
        "withStd": True,
        "withMean": True
    },
    "model_path": "/app/models/best_model",
    "prediction_column": "prediction"
}

metadata_path = "/app/models/model_metadata.json"

os.makedirs("/app/models", exist_ok=True)

with open(metadata_path, "w") as file:
    json.dump(metadata, file, indent=4)

print("Model metadata saved:", metadata_path)

# 8. SAVE TEST PREDICTIONS
output_path = "/app/output/final_test_predictions.parquet"

saved_predictions = test_predictions.select(
    "Date",
    "Target_Date",
    target_col,
    "prediction"
)

(
    saved_predictions
    .write
    .mode("overwrite")
    .parquet(output_path)
)

print("Test predictions saved:", output_path)


# 9. SAVE FINAL EVALUATION METRICS
metrics = [{
    "Model": "Tuned Linear Regression",
    "MAE": float(mae),
    "MSE": float(mse),
    "RMSE": float(rmse),
    "Directional_Accuracy": float(directional_accuracy)
        if directional_accuracy is not None else None
}]

metrics_df = spark.createDataFrame(metrics)

metrics_path = "/app/output/final_test_metrics.csv"

(
    metrics_df
    .coalesce(1)
    .write
    .mode("overwrite")
    .option("header", True)
    .csv(metrics_path)
)

print("Final test metrics saved:", metrics_path)


# 10. DISPLAY PREDICTION PREVIEW
print("\n======TEST PREDICTION PREVIEW======")
saved_predictions.show(10, truncate=False)

spark.stop()
