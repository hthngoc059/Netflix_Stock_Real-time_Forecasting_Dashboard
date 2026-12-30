"""
EXPANDING WINDOW WALK-FORWARD BACKTESTING
==========================================

Purpose:
    Evaluate the selected Linear Regression model across
    multiple chronological testing periods.

Method:
    Expanding Window Walk-Forward Backtesting.

Initial training:
    Training + Validation datasets.

Testing:
    The Test dataset is divided into 4 chronological folds.

For each fold:
    1. Train using all previously available observations.
    2. Fit a new ML Pipeline.
    3. Predict the next testing window.
    4. Calculate evaluation metrics.
    5. Add the observed testing window to training
       before moving to the next fold.

Model:
    Linear Regression

Hyperparameters:
    maxIter = 200
    regParam = 0.1
    elasticNetParam = 0.0

Feature set:
    Experiment A - All Features (34 features).
"""

import os
import math

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import NumericType

from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.regression import LinearRegression
from pyspark.ml.evaluation import RegressionEvaluator


# 1. INITIALIZE SPARK

spark = (
    SparkSession.builder
    .appName("Netflix_Walk_Forward_Backtesting")
    .master("local[*]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# 2. LOAD DATA

input_path = "/app/data/processed/split_data.parquet"

df = spark.read.parquet(input_path)

train_df = df.filter(F.col("Dataset") == "train")

validation_df = df.filter(F.col("Dataset") == "validation")

test_df = df.filter(F.col("Dataset") == "test")

# Initial training dataset
initial_train_df = train_df.unionByName(validation_df)

print("\n======BACKTESTING DATA======")

print("Initial training rows:", initial_train_df.count())
print("Total test rows:", test_df.count())


# 3. DEFINE FEATURES AND TARGET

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

print("\nNumber of features:", len(feature_cols))

if len(feature_cols) != 34:
    raise ValueError(
        f"Expected 34 features, found {len(feature_cols)}."
    )

if initial_train_df.filter(
    F.col(target_col).isNull()
).count() > 0:
    raise ValueError("Null target values in initial training data.")

if test_df.filter(
    F.col(target_col).isNull()
).count() > 0:
    raise ValueError("Null target values in test data.")


# 4. CREATE CHRONOLOGICAL TEST FOLDS

# Sort testing observations by Target_Date.
# This guarantees that each fold represents a later period.

window_spec = Window.orderBy(
    F.col("Target_Date"),
    F.col("Date")
)

indexed_test_df = (
    test_df
    .withColumn(
        "row_number",
        F.row_number().over(window_spec)
    )
    .cache()
)

total_test_rows = indexed_test_df.count()

num_folds = 4

fold_size = math.ceil(total_test_rows / num_folds)

print("\n======FOLD CONFIGURATION======")
print("Number of folds:", num_folds)
print("Total testing rows:", total_test_rows)
print("Approximate rows per fold:", fold_size)


# 5. DEFINE EVALUATION FUNCTIONS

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


def calculate_metrics(predictions):

    mae = evaluator_mae.evaluate(predictions)

    mse = evaluator_mse.evaluate(predictions)

    rmse = evaluator_rmse.evaluate(predictions)

    # Directional Accuracy:
    # Predictions equal to zero are counted as incorrect
    # when the actual return is non-zero.

    directional_accuracy = (
        predictions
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
            ).alias("DA")
        )
        .first()["DA"]
    )

    # Zero-return baseline:
    # Always predicts the next-day log return as zero.

    baseline_stats = predictions.select(
        F.avg(F.abs(F.col(target_col))).alias("MAE"),
        F.avg(F.pow(F.col(target_col), 2)).alias("MSE")
    ).first()

    baseline_mae = baseline_stats["MAE"]

    baseline_mse = baseline_stats["MSE"]

    baseline_rmse = math.sqrt(baseline_mse)

    return {
        "MAE": float(mae),
        "MSE": float(mse),
        "RMSE": float(rmse),
        "Directional_Accuracy": (
            float(directional_accuracy)
            if directional_accuracy is not None
            else None
        ),
        "Baseline_MAE": float(baseline_mae),
        "Baseline_RMSE": float(baseline_rmse)
    }


# 6. EXPANDING WINDOW WALK-FORWARD

fold_metrics = []

fold_predictions = []

for fold in range(num_folds):

    start_row = fold * fold_size + 1

    end_row = min(
        (fold + 1) * fold_size,
        total_test_rows
    )

    if start_row > total_test_rows:
        break

    print("\n" + "=" * 55)
    print(f"FOLD {fold + 1}")
    print("=" * 55)

    # Current testing window
    current_test_df = (
        indexed_test_df
        .filter(
            (F.col("row_number") >= start_row)
            & (F.col("row_number") <= end_row)
        )
        .drop("row_number")
    )

    # Add all previously observed test windows
    # to the training dataset.

    previous_test_df = (
        indexed_test_df
        .filter(F.col("row_number") < start_row)
        .drop("row_number")
    )

    expanding_train_df = (
        initial_train_df
        .unionByName(previous_test_df)
    )

    training_data = expanding_train_df.select(
        *feature_cols,
        target_col
    )

    testing_data = current_test_df.select(
        "Date",
        "Target_Date",
        *feature_cols,
        target_col
    )

    train_count = training_data.count()

    test_count = testing_data.count()

    print("Training rows:", train_count)
    print("Testing rows:", test_count)

    # BUILD A NEW PIPELINE FOR EACH FOLD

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

    pipeline = Pipeline(
        stages=[
            assembler,
            scaler,
            lr
        ]
    )

    # Fit using only data available before this fold.
    fold_model = pipeline.fit(training_data)

    # Predict the current testing window.
    predictions = fold_model.transform(testing_data)

    if predictions.count() != test_count:
        raise ValueError(
            f"Fold {fold + 1}: prediction count mismatch."
        )

    # EVALUATE CURRENT FOLD

    results = calculate_metrics(predictions)

    print("\nFold Evaluation Results:")

    for metric, value in results.items():
        print(f"{metric}: {value}")

    fold_metrics.append({
        "Fold": fold + 1,
        "Training_Rows": train_count,
        "Testing_Rows": test_count,
        **results
    })

    # Save predictions for this fold.
    fold_prediction_df = predictions.select(
        F.lit(fold + 1).alias("Fold"),
        "Date",
        "Target_Date",
        target_col,
        "prediction"
    )

    fold_predictions.append(fold_prediction_df)


# 7. SAVE BACKTESTING RESULTS

if not fold_metrics:
    raise ValueError("No backtesting folds were evaluated.")

metrics_df = spark.createDataFrame(fold_metrics)

print("\n========== BACKTESTING SUMMARY ==========")

metrics_df.orderBy("Fold").show(
    num_folds,
    truncate=False
)

# Save metrics
metrics_path = "/app/output/backtesting_results.csv"

(
    metrics_df
    .coalesce(1)
    .write
    .mode("overwrite")
    .option("header", True)
    .csv(metrics_path)
)

print("Backtesting metrics saved:", metrics_path)


# 8. SAVE ALL BACKTESTING PREDICTIONS
all_predictions = fold_predictions[0]

for prediction_df in fold_predictions[1:]:
    all_predictions = all_predictions.unionByName(
        prediction_df
    )

predictions_path = "/app/output/backtesting_predictions.parquet"

(
    all_predictions
    .write
    .mode("overwrite")
    .parquet(predictions_path)
)

print("Backtesting predictions saved:", predictions_path)


# OVERALL BACKTESTING EVALUATION

print("\n======OVERALL BACKTESTING RESULTS======")

overall_metrics = calculate_metrics(
    all_predictions
)

for metric, value in overall_metrics.items():
    print(f"{metric}: {value}")


# 9. CLEAN UP
indexed_test_df.unpersist()

spark.stop()
