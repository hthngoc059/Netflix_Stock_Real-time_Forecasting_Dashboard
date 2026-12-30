from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

spark = (
    SparkSession.builder
    .appName("Netflix_Data_Splitting")
    .master("local[*]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

input_path = "/app/data/processed/model_ready_data.parquet"
df = spark.read.parquet(input_path)

# Sort observations chronologically
df = df.orderBy("Target_Date")

# Calculate dataset sizes (70% training, 10% validation, 20% testing)
total_rows = df.count()

train_end = int(total_rows * 0.70)
validation_end = int(total_rows * 0.80)

print("Total rows:", total_rows)
print("Training rows:", train_end)
print("Validation rows:", validation_end - train_end)
print("Testing rows:", total_rows - validation_end)

# Assign chronological row numbers
window = Window.orderBy("Target_Date")

# Split the dataset into training, validation, and testing sets
split_df = (
    df
    .withColumn("_row_number", F.row_number().over(window))
    .withColumn(
        "Dataset",
        F.when(F.col("_row_number") <= train_end, "train")
        .when(F.col("_row_number") <= validation_end, "validation")
        .otherwise("test")
    )
    .drop("_row_number")
)

train_df = split_df.filter(F.col("Dataset") == "train")
validation_df = split_df.filter(F.col("Dataset") == "validation")
test_df = split_df.filter(F.col("Dataset") == "test")

print("Train:", train_df.count())
print("Validation:", validation_df.count())
print("Test:", test_df.count())

output_path = "/app/data/processed/split_data.parquet"

split_df.write.mode("overwrite").parquet(output_path)

print("Split dataset saved successfully!")
print("Path:", output_path)