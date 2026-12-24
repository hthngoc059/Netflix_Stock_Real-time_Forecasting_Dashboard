"""
ENSEMBLE AND HYBRID MODEL EXPERIMENTS
=====================================

Purpose:
    Evaluate whether combining multiple trained regression models
    can improve next-day Netflix stock return forecasting.

Target:
    Next_Day_Log_Return

Models:
    1. Tuned Linear Regression
    2. Tuned Random Forest
    3. Tuned Gradient Boosted Trees (GBT)

Ensemble approaches:
    1. LR + RF: Average of Linear Regression and Random Forest.
    2. LR + GBT: Average of Linear Regression and GBT.
    3. Equal-weight Ensemble: Average of all three models.
    4. Weighted Ensemble: Assigns more weight to Linear Regression.

Hybrid approach:
    Combines Linear Regression predictions with a zero-return
    baseline using a parameter alpha:

        Hybrid Prediction = alpha * LR Prediction

    alpha = 0:
        Always predicts zero return (baseline).

    alpha = 1:
        Uses the original Linear Regression prediction.

    0 < alpha < 1:
        Shrinks the Linear Regression prediction toward zero.

Evaluation:
    MAE, MSE, RMSE, and Directional Accuracy.

Important:
    All experiments are evaluated on the validation dataset.
    The validation results are used to compare model approaches,
    not to claim final performance on unseen data.
"""

import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import PipelineModel


# 1. SPARK SESSION
spark = (
    SparkSession.builder
    .appName("Netflix_Ensemble_Hybrid")
    .master("local[*]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# 2. LOAD VALIDATION DATA

data_path = "/app/data/processed/split_data.parquet"

df = spark.read.parquet(data_path)

validation_df = df.filter(
    F.col("Dataset") == "validation"
)

target_col = "Next_Day_Log_Return"

print("Validation rows:", validation_df.count())


# 3. LOAD TUNED MODELS
# These paths must point to the best models from Experiment A (All Features - 34 features).
# Each model was saved separately by hyperparameter_tuning.py.

experiment_path = (
    "/app/models/validation/Experiment_A_All_Features"
)

lr_model_path = (
    f"{experiment_path}/LinearRegression"
)

rf_model_path = (
    f"{experiment_path}/RandomForest"
)

gbt_model_path = (
    f"{experiment_path}/GBT"
)

# Check whether all model directories exist.
for model_path in [
    lr_model_path,
    rf_model_path,
    gbt_model_path
]:
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

# Load the fitted PipelineModels.
lr_model = PipelineModel.load(lr_model_path)

rf_model = PipelineModel.load(rf_model_path)

gbt_model = PipelineModel.load(gbt_model_path)

print("\nAll tuned models loaded successfully.")
print("Experiment: A - All Features")
print("Number of features: 34")


# 4. GENERATE PREDICTIONS

base_predictions = validation_df.select(
    "Date",
    "Target_Date",
    target_col
)

lr_predictions = (
    lr_model.transform(validation_df)
    .select(
        "Date",
        F.col("prediction").alias("lr_pred")
    )
)

rf_predictions = (
    rf_model.transform(validation_df)
    .select(
        "Date",
        F.col("prediction").alias("rf_pred")
    )
)

gbt_predictions = (
    gbt_model.transform(validation_df)
    .select(
        "Date",
        F.col("prediction").alias("gbt_pred")
    )
)

predictions = (
    base_predictions
    .join(lr_predictions, on="Date")
    .join(rf_predictions, on="Date")
    .join(gbt_predictions, on="Date")
)

print("\n======PREDICTION PREVIEW======")

predictions.select(
    "Date",
    target_col,
    "lr_pred",
    "rf_pred",
    "gbt_pred"
).show(5, truncate=False)


# 5. EVALUATION FUNCTION
#
# Evaluate regression predictions using:
# MAE, MSE, RMSE, and Directional Accuracy.
#
# Directional Accuracy measures how often the predicted return has the same direction as the actual return.
#
# A zero-return prediction baseline has no predicted direction, so its Directional Accuracy is reported as None (N/A).

def evaluate_prediction(data, prediction_col, model_name):
    error = F.col(target_col) - F.col(prediction_col)

    result = data.agg(
        F.avg(F.abs(error)).alias("MAE"),

        F.avg(
            F.pow(error, 2)
        ).alias("MSE"),

        F.sqrt(
            F.avg(F.pow(error, 2))
        ).alias("RMSE")
    ).first()

    # Calculate Directional Accuracy.
    # Only non-zero predictions have a meaningful predicted direction.
    directional_data = data.filter(
        (F.col(target_col) != 0)
        & (F.col(prediction_col) != 0)
    )

    directional_count = directional_data.count()

    if directional_count == 0:
        directional_accuracy = None

    else:
        directional_accuracy = (
            directional_data
            .select(
                F.avg(
                    F.when(
                        F.signum(F.col(target_col))
                        == F.signum(F.col(prediction_col)),
                        1.0
                    ).otherwise(0.0)
                ).alias("Directional_Accuracy")
            )
            .first()["Directional_Accuracy"]
        )

    return {
        "Model": model_name,
        "MAE": float(result["MAE"]),
        "MSE": float(result["MSE"]),
        "RMSE": float(result["RMSE"]),
        "Directional_Count": directional_count,
        "Directional_Accuracy": (
            float(directional_accuracy)
            if directional_accuracy is not None
            else None
        )
    }


# 6. ENSEMBLE EXPERIMENTS 
#
# Ensemble learning combines predictions from multiple models to investigate whether their combined predictions can reduce
# forecasting errors.
#
# Different weighting strategies are tested:
#
# 1. LR_RF_Ensemble:
#    Average of Linear Regression and Random Forest.
#
# 2. LR_GBT_Ensemble:
#    Average of Linear Regression and GBT.
#
# 3. Equal_Weight_Ensemble:
#    Gives equal importance to all three models.
#
# 4. Weighted_Ensemble:
#    Assigns 50% weight to Linear Regression,
#    25% to Random Forest, and 25% to GBT.
#
# The individual tuned Linear Regression model is also included as a reference for comparison.

print("\n======ENSEMBLE EXPERIMENTS======")

predictions = (
    predictions
    .withColumn(
        "lr_rf_pred",
        (F.col("lr_pred") + F.col("rf_pred")) / 2
    )
    .withColumn(
        "lr_gbt_pred",
        (F.col("lr_pred") + F.col("gbt_pred")) / 2
    )
    .withColumn(
        "equal_ensemble_pred",
        (
            F.col("lr_pred")
            + F.col("rf_pred")
            + F.col("gbt_pred")
        ) / 3
    )
    .withColumn(
        "weighted_ensemble_pred",
        (
            0.5 * F.col("lr_pred")
            + 0.25 * F.col("rf_pred")
            + 0.25 * F.col("gbt_pred")
        )
    )
)

results = []

ensemble_candidates = [
    ("Tuned_LinearRegression", "lr_pred"),
    ("LR_RF_Ensemble", "lr_rf_pred"),
    ("LR_GBT_Ensemble", "lr_gbt_pred"),
    ("Equal_Weight_Ensemble", "equal_ensemble_pred"),
    ("Weighted_Ensemble", "weighted_ensemble_pred")
]

for model_name, prediction_col in ensemble_candidates:

    metrics = evaluate_prediction(
        predictions,
        prediction_col,
        model_name
    )

    results.append(metrics)

    print(f"\n{model_name}")
    print("MAE:", metrics["MAE"])
    print("RMSE:", metrics["RMSE"])
    print(
        "Directional Accuracy:",
        metrics["Directional_Accuracy"]
    )


# 7. HYBRID EXPERIMENTS
#
# This experiment investigates whether shrinking the Linear Regression prediction toward zero can improve forecasting.
#
# Formula:
#
#     Hybrid Prediction = alpha * LR Prediction
#
# alpha = 0.00:
#     Always predicts zero return.
#     This is equivalent to the zero-return baseline.
#
# alpha = 0.25, 0.50, 0.75:
#     Reduces the magnitude of LR predictions.
#
# alpha = 1.00:
#     Uses the original LR predictions without modification.
#
# This is a shrinkage experiment rather than an ensemble of two independently trained machine learning models.

print("\n======HYBRID EXPERIMENTS======")

alpha_values = [
    0.00,
    0.25,
    0.50,
    0.75,
    1.00
]

for alpha in alpha_values:

    alpha_label = int(alpha * 100)
    prediction_col = f"hybrid_alpha_{alpha_label:03d}"

    hybrid_df = predictions.withColumn(
        prediction_col,
        F.lit(alpha) * F.col("lr_pred")
    )

    metrics = evaluate_prediction(
        hybrid_df,
        prediction_col,
        f"Hybrid_alpha_{alpha}"
    )

    results.append(metrics)

    print(f"\nHybrid alpha = {alpha}")
    print("MAE:", metrics["MAE"])
    print("RMSE:", metrics["RMSE"])
    print(
        "Directional Accuracy:",
        metrics["Directional_Accuracy"]
    )


# 8. COMPARE ALL EXPERIMENTS
#
# Sort all candidate approaches by validation RMSE.
# Lower RMSE indicates smaller prediction errors.
#
# MAE and Directional Accuracy are also considered when interpreting the final comparison.
#
# The best validation result is not automatically assumed to be a strong forecasting model on unseen test data.

print("\n======FINAL EXPERIMENT COMPARISON======")

results_df = spark.createDataFrame(results)

results_df = results_df.orderBy(
    F.col("RMSE").asc(),
    F.col("MAE").asc()
)

results_df.show(
    20,
    truncate=False
)


# 9. SAVE RESULTS
output_path = (
    "/app/output/ensemble_hybrid_results"
)

results_df.coalesce(1).write.mode(
    "overwrite"
).option(
    "header", True
).csv(output_path)

print("\nResults saved:", output_path)


# Save prediction data for further analysis
predictions.write.mode(
    "overwrite"
).parquet(
    "/app/output/ensemble_hybrid_predictions.parquet"
)

print("Predictions saved successfully.")


# 10. BEST EXPERIMENT ON VALIDATION

best_result = results_df.first()

print("\n======BEST VALIDATION RESULT======")
print("Model:", best_result["Model"])
print("MAE:", best_result["MAE"])
print("MSE:", best_result["MSE"])
print("RMSE:", best_result["RMSE"])
print(
    "Directional Accuracy:",
    best_result["Directional_Accuracy"]
)

spark.stop()
