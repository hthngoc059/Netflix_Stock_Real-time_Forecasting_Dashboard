from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.regression import (
    LinearRegression,
    RandomForestRegressor,
    GBTRegressor
)

import os


# 1. SPARK SESSION
spark = (
    SparkSession.builder
    .appName("Netflix_Hyperparameter_Tuning")
    .master("local[*]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# 2. LOAD DATA

data_path = "/app/data/processed/split_data.parquet"

df = spark.read.parquet(data_path)

train_df = df.filter(F.col("Dataset") == "train")
validation_df = df.filter(F.col("Dataset") == "validation")

print("\n======DATA INFORMATION======")
print("Training rows:", train_df.count())
print("Validation rows:", validation_df.count())


# 3. FEATURE SELECTION

target_col = "Next_Day_Log_Return"

# Experiment A: All 34 features
all_features = [
    "Open", "High", "Low", "Close", "Volume",
    "Prev_Close", "Log_Return", "Intraday_Return",
    "Overnight_Gap", "Absolute_Return",
    "SMA_5", "SMA_10", "SMA_20",
    "Close_SMA_Ratio_5", "Close_SMA_Ratio_10",
    "Close_SMA_Ratio_20",
    "RSI_14", "STOCH_K_14", "STOCH_D_3",
    "Bollinger_Middle", "Bollinger_Upper",
    "Bollinger_Lower",
    "Rolling_Volatility_5", "Rolling_Volatility_21",
    "Log_Volume", "Volume_Ratio_20",
    "Return_Lag_1", "Absolute_Return_Lag_1",
    "Return_Lag_2", "Absolute_Return_Lag_2",
    "Return_Lag_3", "Absolute_Return_Lag_3",
    "Return_Lag_5", "Absolute_Return_Lag_5"
]

# Experiment B: Reduced features
reduced_features = [
    f for f in all_features
    if f not in [
        "Bollinger_Middle",
        "Log_Volume",
        "STOCH_D_3"
    ]
]

# Experiment C: Return and Momentum features
return_momentum_features = [
    "Log_Return",
    "Intraday_Return",
    "Overnight_Gap",
    "Absolute_Return",
    "RSI_14",
    "STOCH_K_14",
    "Close_SMA_Ratio_5",
    "Close_SMA_Ratio_10",
    "Close_SMA_Ratio_20",
    "Rolling_Volatility_5",
    "Rolling_Volatility_21",
    "Volume_Ratio_20",
    "Return_Lag_1",
    "Absolute_Return_Lag_1",
    "Return_Lag_2",
    "Absolute_Return_Lag_2",
    "Return_Lag_3",
    "Absolute_Return_Lag_3",
    "Return_Lag_5",
    "Absolute_Return_Lag_5"
]

# Select experiment
EXPERIMENT_NAME = "Experiment_A_All_Features"

experiment_features = {
    "Experiment_A_All_Features": all_features,
    "Experiment_B_Reduced_Features": reduced_features,
    "Experiment_C_Return_Momentum": return_momentum_features
}

feature_cols = experiment_features[EXPERIMENT_NAME]

print("\n====== FEATURE INFORMATION ======")
print("Experiment:", EXPERIMENT_NAME)
print("Number of features:", len(feature_cols))
print("Features:", feature_cols)

# Check whether all selected features exist
missing_features = [
    col for col in feature_cols
    if col not in df.columns
]

if missing_features:
    raise ValueError(f"Missing features: {missing_features}")


# 4. EVALUATION FUNCTION

def evaluate_model(model, validation_data):
    predictions = model.transform(validation_data)

    error = (
        F.col(target_col) - F.col("prediction")
    )

    metrics = predictions.agg(
        F.avg(F.abs(error)).alias("MAE"),
        F.avg(F.pow(error, 2)).alias("MSE"),
        F.sqrt(F.avg(F.pow(error, 2))).alias("RMSE"),

        F.avg(
            F.when(
                F.col(target_col) != 0,
                (
                    F.signum(F.col(target_col))
                    == F.signum(F.col("prediction"))
                ).cast("double")
            )
        ).alias("Directional_Accuracy")
    ).first()

    return {
        "MAE": float(metrics["MAE"]),
        "MSE": float(metrics["MSE"]),
        "RMSE": float(metrics["RMSE"]),
        "Directional_Accuracy": float(
            metrics["Directional_Accuracy"]
        )
    }


# 5. DEFINE FEATURE PIPELINES

assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol="raw_features"
)

scaler = StandardScaler(
    inputCol="raw_features",
    outputCol="features",
    withStd=True,
    withMean=True
)


# 6. HYPERPARAMETER CONFIGURATIONS

lr_configs = [
    (reg, elastic)
    for reg in [0.0, 0.001, 0.01, 0.1, 1.0]
    for elastic in [0.0, 0.5, 1.0]
]

rf_configs = [
    (trees, depth)
    for trees in [100, 200]
    for depth in [3, 5, 7]
]

gbt_configs = [
    (iterations, depth)
    for iterations in [30, 50, 100]
    for depth in [2, 3]
]


results = []


# 7. TUNE LINEAR REGRESSION

print("\n======TUNING LINEAR REGRESSION======")

for index, (reg, elastic) in enumerate(lr_configs, start=1):
    print(
        f"\nConfiguration {index}/{len(lr_configs)}:"
        f" regParam={reg}, elasticNetParam={elastic}"
    )

    lr = LinearRegression(
        featuresCol="features",
        labelCol=target_col,
        predictionCol="prediction",
        maxIter=200,
        regParam=reg,
        elasticNetParam=elastic
    )

    pipeline = Pipeline(
        stages=[assembler, scaler, lr]
    )

    fitted_model = pipeline.fit(train_df)

    metrics = evaluate_model(
        fitted_model,
        validation_df
    )

    results.append({
        "Model": "LinearRegression",
        "Parameters": (
            f"regParam={reg}, elasticNetParam={elastic}"
        ),
        **metrics
    })

    print("MAE:", metrics["MAE"])
    print("RMSE:", metrics["RMSE"])
    print(
        "Directional Accuracy:",
        metrics["Directional_Accuracy"]
    )


# 8. TUNE RANDOM FOREST

print("\n======TUNING RANDOM FOREST======")

for index, (trees, depth) in enumerate(rf_configs, start=1):
    print(
        f"\nConfiguration {index}/{len(rf_configs)}:"
        f" numTrees={trees}, maxDepth={depth}"
    )

    rf = RandomForestRegressor(
        featuresCol="raw_features",
        labelCol=target_col,
        predictionCol="prediction",
        numTrees=trees,
        maxDepth=depth,
        seed=42
    )

    pipeline = Pipeline(
        stages=[assembler, rf]
    )

    fitted_model = pipeline.fit(train_df)

    metrics = evaluate_model(
        fitted_model,
        validation_df
    )

    results.append({
        "Model": "RandomForest",
        "Parameters": (
            f"numTrees={trees}, maxDepth={depth}"
        ),
        **metrics
    })

    print("MAE:", metrics["MAE"])
    print("RMSE:", metrics["RMSE"])
    print(
        "Directional Accuracy:",
        metrics["Directional_Accuracy"]
    )


# 9. TUNE GBT

print("\n======TUNING GBT======")

for index, (iterations, depth) in enumerate(
    gbt_configs, start=1
):

    print(
        f"\nConfiguration {index}/{len(gbt_configs)}:"
        f" maxIter={iterations}, maxDepth={depth}"
    )

    gbt = GBTRegressor(
        featuresCol="raw_features",
        labelCol=target_col,
        predictionCol="prediction",
        maxIter=iterations,
        maxDepth=depth,
        seed=42
    )

    pipeline = Pipeline(
        stages=[assembler, gbt]
    )

    fitted_model = pipeline.fit(train_df)

    metrics = evaluate_model(
        fitted_model,
        validation_df
    )

    results.append({
        "Model": "GBT",
        "Parameters": (
            f"maxIter={iterations}, maxDepth={depth}"
        ),
        **metrics
    })

    print("MAE:", metrics["MAE"])
    print("RMSE:", metrics["RMSE"])
    print(
        "Directional Accuracy:",
        metrics["Directional_Accuracy"]
    )


# 10. COMPARE ALL CONFIGURATIONS

print("\n======TUNING RESULTS======")

results_df = spark.createDataFrame(results)

results_df = results_df.orderBy(
    F.col("RMSE").asc(),
    F.col("MAE").asc()
)

results_df.show(30, truncate=False)


# 11. SAVE TUNING RESULTS

results_path = (f"/app/output/{EXPERIMENT_NAME}/hyperparameter_tuning_results")

os.makedirs(
    f"/app/output/{EXPERIMENT_NAME}",
    exist_ok=True
)

results_df.coalesce(1).write.mode(
    "overwrite"
).option(
    "header", True
).csv(results_path)

print("\nTuning results saved:", results_path)


# 12. SELECT BEST CONFIGURATION PER MODEL

best_configs = (
    results_df
    .groupBy("Model")
    .agg(
        F.min("RMSE").alias("Best_RMSE")
    )
)

best_results = (
    results_df.alias("r")
    .join(
        best_configs.alias("b"),
        (
            (F.col("r.Model") == F.col("b.Model"))
            & (F.col("r.RMSE") == F.col("b.Best_RMSE"))
        ),
        "inner"
    )
    .select("r.*")
    .orderBy("RMSE", "MAE")
)

print("\n======BEST CONFIGURATION PER MODEL======")
best_results.show(truncate=False)


# 13. RETRAIN AND SAVE BEST MODEL OF EACH FAMILY

print("\n======SAVING BEST TUNED MODELS======")

best_rows = best_results.collect()

for row in best_rows:

    model_name = row["Model"]
    params = row["Parameters"]

    print(f"\nRetraining {model_name}: {params}")

    if model_name == "LinearRegression":

        param_values = dict(
            item.split("=")
            for item in params.split(", ")
        )

        lr = LinearRegression(
            featuresCol="features",
            labelCol=target_col,
            predictionCol="prediction",
            maxIter=200,
            regParam=float(param_values["regParam"]),
            elasticNetParam=float(
                param_values["elasticNetParam"]
            )
        )

        pipeline = Pipeline(
            stages=[assembler, scaler, lr]
        )

    elif model_name == "RandomForest":

        param_values = dict(
            item.split("=")
            for item in params.split(", ")
        )

        rf = RandomForestRegressor(
            featuresCol="raw_features",
            labelCol=target_col,
            predictionCol="prediction",
            numTrees=int(param_values["numTrees"]),
            maxDepth=int(param_values["maxDepth"]),
            seed=42
        )

        pipeline = Pipeline(
            stages=[assembler, rf]
        )

    else:

        param_values = dict(
            item.split("=")
            for item in params.split(", ")
        )

        gbt = GBTRegressor(
            featuresCol="raw_features",
            labelCol=target_col,
            predictionCol="prediction",
            maxIter=int(param_values["maxIter"]),
            maxDepth=int(param_values["maxDepth"]),
            seed=42
        )

        pipeline = Pipeline(
            stages=[assembler, gbt]
        )

    best_model = pipeline.fit(train_df)

    model_path = (
        f"/app/models/tuned/{EXPERIMENT_NAME}/{model_name}"
    )

    best_model.write().overwrite().save(model_path)

    print("Saved:", model_path)

spark.stop()
