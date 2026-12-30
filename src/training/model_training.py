# 1. IMPORT LIBRARIES
import os

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import NumericType

from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.regression import (
    LinearRegression,
    RandomForestRegressor,
    GBTRegressor
)
from pyspark.ml.evaluation import RegressionEvaluator


# 2. INITIALIZE SPARK

spark = (
    SparkSession.builder
    .appName("Netflix_Model_Training")
    .master("local[*]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


# 3. LOAD DATA
input_path = "/app/data/processed/split_data.parquet"

df = spark.read.parquet(input_path)

train_df = df.filter(F.col("Dataset") == "train")
validation_df = df.filter(F.col("Dataset") == "validation")

print("\n======DATA INFORMATION======")
print("Training rows:", train_df.count())
print("Validation rows:", validation_df.count())


# 4. DEFINE FEATURES AND TARGET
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
EXPERIMENT_NAME = "Experiment_C_Return_Momentum"

experiment_features = {
    "Experiment_A_All_Features": all_features,
    "Experiment_B_Reduced_Features": reduced_features,
    "Experiment_C_Return_Momentum": return_momentum_features
}

feature_cols = experiment_features[EXPERIMENT_NAME]

print("\n======FEATURE INFORMATION======")
print("Number of features:", len(feature_cols))
print("Features:", feature_cols)

if len(feature_cols) == 0:
    raise ValueError("No numerical features found!")

# Select only required columns
train_data = train_df.select(
    *feature_cols,
    target_col
)

validation_data = validation_df.select(
    *feature_cols,
    target_col
)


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


def evaluate_model(predictions, model_name):

    mae = evaluator_mae.evaluate(predictions)
    mse = evaluator_mse.evaluate(predictions)
    rmse = evaluator_rmse.evaluate(predictions)

    # Directional Accuracy:
    # Compare positive/negative directions.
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
            ).alias("Directional_Accuracy")
        )
        .first()["Directional_Accuracy"]
    )

    return {
        "Model": model_name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "Directional_Accuracy": directional_accuracy
    }


# 6. DEFINE MACHINE LEARNING MODELS
# Linear Regression
lr_assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol="features_raw"
)

lr_scaler = StandardScaler(
    inputCol="features_raw",
    outputCol="features",
    withStd=True,
    withMean=True
)

lr = LinearRegression(
    featuresCol="features",
    labelCol=target_col,
    predictionCol="prediction",
    maxIter=100,
    regParam=0.01,
    elasticNetParam=0.0
)

lr_pipeline = Pipeline(
    stages=[
        lr_assembler,
        lr_scaler,
        lr
    ]
)


# Random Forest
rf_assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol="features"
)

rf = RandomForestRegressor(
    featuresCol="features",
    labelCol=target_col,
    predictionCol="prediction",
    numTrees=100,
    maxDepth=5,
    seed=42
)

rf_pipeline = Pipeline(
    stages=[
        rf_assembler,
        rf
    ]
)


# Gradient-Boosted Trees
gbt_assembler = VectorAssembler(
    inputCols=feature_cols,
    outputCol="features"
)

gbt = GBTRegressor(
    featuresCol="features",
    labelCol=target_col,
    predictionCol="prediction",
    maxIter=50,
    maxDepth=3,
    seed=42
)

gbt_pipeline = Pipeline(
    stages=[
        gbt_assembler,
        gbt
    ]
)


# 7. TRAIN AND EVALUATE MODELS
models = {
    "LinearRegression": lr_pipeline,
    "RandomForest": rf_pipeline,
    "GBT": gbt_pipeline
}

results = []
all_predictions = []

experiment_model_path = f"/app/models/validation/{EXPERIMENT_NAME}"
experiment_output_path = f"/app/output/{EXPERIMENT_NAME}"

os.makedirs(experiment_model_path, exist_ok=True)
os.makedirs(experiment_output_path, exist_ok=True)

print("\n======MODEL TRAINING======")

for model_name, pipeline in models.items():

    print(f"\nTraining {model_name}...")

    # Fit using training data only
    fitted_model = pipeline.fit(train_data)

    # Evaluate using validation data
    predictions = fitted_model.transform(validation_data)

    # Calculate evaluation metrics
    metrics = evaluate_model(predictions, model_name)
    results.append(metrics)

    print(f"\n{model_name} Results:")
    for metric, value in metrics.items():
        print(f"{metric}: {value}")

    # Save trained model

    model_path = f"{experiment_model_path}/{model_name}"

    fitted_model.write().overwrite().save(model_path)

    print("Model saved:", model_path)

    # Keep predictions for later analysis
    model_predictions = (
        predictions
        .select(
            "Next_Day_Log_Return",
            "prediction"
        )
        .withColumn("Model", F.lit(model_name))
    )

    all_predictions.append(model_predictions)



# 8. CREATE MODEL COMPARISON TABLE

results_df = spark.createDataFrame(results)

results_df = results_df.orderBy(
    F.col("RMSE").asc()
)

print("\n======MODEL COMPARISON======")
results_df.show(truncate=False)



# 9. SAVE MODEL COMPARISON

comparison_path = f"{experiment_output_path}/model_comparison.csv"

(
    results_df
    .coalesce(1)
    .write
    .mode("overwrite")
    .option("header", True)
    .csv(comparison_path)
)

print("Model comparison saved:", comparison_path)


# 10. SAVE VALIDATION PREDICTIONS

combined_predictions = all_predictions[0]

for prediction_df in all_predictions[1:]:
    combined_predictions = combined_predictions.unionByName(
        prediction_df
    )

prediction_path = f"{experiment_output_path}/validation_predictions.parquet"

(
    combined_predictions
    .write
    .mode("overwrite")
    .parquet(prediction_path)
)

print("Validation predictions saved:", prediction_path)


# 11. IDENTIFY BEST MODEL

best_model = results_df.first()

print("\n======BEST MODEL ON VALIDATION======")
print("Model:", best_model["Model"])
print("MAE:", best_model["MAE"])
print("MSE:", best_model["MSE"])
print("RMSE:", best_model["RMSE"])
print(
    "Directional Accuracy:",
    best_model["Directional_Accuracy"]
)

spark.stop()