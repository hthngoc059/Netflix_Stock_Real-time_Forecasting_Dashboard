import json

from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel
from pyspark.sql import functions as F


# 1. Initialize Spark
spark = (
    SparkSession.builder
    .appName("Verify_Saved_Netflix_Model")
    .master("local[*]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


# 2. Load metadata
metadata_path = "/app/models/model_metadata.json"

with open(metadata_path, "r") as file:
    metadata = json.load(file)

model_path = metadata["model_path"]
feature_cols = metadata["features"]

print("\n======MODEL METADATA======")
print("Model:", metadata["model_name"])
print("Feature count:", metadata["feature_count"])
print("Target:", metadata["target"])
print("Model path:", model_path)


# 3. Load saved Spark ML PipelineModel
print("\n======LOADING SAVED MODEL======")

model = PipelineModel.load(model_path)

print("Model loaded successfully!")


# 4. Load test data
data_path = "/app/data/processed/split_data.parquet"

df = spark.read.parquet(data_path)

test_df = (
    df.filter(F.col("Dataset") == "test")
    .select(
        "Date",
        "Target_Date",
        *feature_cols,
        metadata["target"]
    )
)

print("\nTest rows:", test_df.count())


# 5. Generate predictions
print("\n======MODEL PREDICTION======")

predictions = model.transform(test_df)

predictions.select(
    "Date",
    "Target_Date",
    metadata["target"],
    metadata["prediction_column"]
).show(10, truncate=False)


# 6. Verify prediction results
prediction_count = predictions.count()

null_predictions = predictions.filter(
    F.col(metadata["prediction_column"]).isNull()
).count()

print("\n======VERIFICATION RESULTS======")
print("Prediction rows:", prediction_count)
print("Null predictions:", null_predictions)

if prediction_count != test_df.count():
    raise ValueError("Prediction count does not match test rows.")

if null_predictions > 0:
    raise ValueError("Null predictions detected.")

print("\nSaved model verification successful!")

spark.stop()
