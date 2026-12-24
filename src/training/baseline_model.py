"""
For the Next_Day_Log_Return forecasting problem, the simplest baseline is:

    y_hat(t+1) = 0

This means the model always predicts the next day's log return as 0, 
basically assuming the price doesn't change.
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

# 1. Initialize Spark
spark = (
    SparkSession.builder
    .appName("Netflix_Baseline_Model")
    .master("local[*]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# 2. Load split dataset
input_path = "/app/data/processed/split_data.parquet"

df = spark.read.parquet(input_path)

# 3. Select test dataset
test_df = df.filter(F.col("Dataset") == "test")

# 4. Baseline prediction: always predict zero
predictions = test_df.withColumn(
    "prediction",
    F.lit(0.0)
)

# 5. Calculate evaluation metrics
metrics = predictions.select(
    F.avg(
        F.abs(F.col("Next_Day_Log_Return") - F.col("prediction"))
    ).alias("MAE"),

    F.avg(
        F.pow(
            F.col("Next_Day_Log_Return") - F.col("prediction"), 2
        )
    ).alias("MSE"),

    F.sqrt(
        F.avg(
            F.pow(
                F.col("Next_Day_Log_Return") - F.col("prediction"), 2
            )
        )
    ).alias("RMSE"),

    F.avg(
        F.when(
            F.col("Next_Day_Log_Return") > 0, 1.0
        ).otherwise(0.0)
    ).alias("Positive_Return_Rate")
)

print("======BASELINE MODEL IN TEST SET======")
metrics.show(truncate=False)

# 6. Calculate directional accuracy
directional_accuracy = predictions.select(
    F.avg(
        F.when(
            F.signum(F.col("Next_Day_Log_Return"))
            == F.signum(F.col("prediction")),
            1.0
        ).otherwise(0.0)
    ).alias("Directional_Accuracy")
)

directional_accuracy.show(truncate=False)

# BASELINE MODEL IN VALIDATION DATASET 
validation_df = df.filter(
    F.col("Dataset") == "validation"
)

predictions = validation_df.withColumn(
    "prediction",
    F.lit(0.0)
)

metrics = predictions.select(
    F.avg(
        F.abs(
            F.col("Next_Day_Log_Return") - F.col("prediction")
        )
    ).alias("MAE"),

    F.avg(
        F.pow(
            F.col("Next_Day_Log_Return") - F.col("prediction"),
            2
        )
    ).alias("MSE"),

    F.sqrt(
        F.avg(
            F.pow(
                F.col("Next_Day_Log_Return") - F.col("prediction"),
                2
            )
        )
    ).alias("RMSE")
)

print("======BASELINE MODEL IN VALIDATION SET======")
metrics.show(truncate=False)

spark.stop()