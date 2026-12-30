from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import NumericType
from itertools import combinations
import os

# 1. INITIALIZE SPARK

spark = (
    SparkSession.builder
    .appName("FeatureAnalysis")
    .master("local[*]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# 2. LOAD DATA


path = "/app/data/processed/split_data.parquet"
df = spark.read.parquet(path)

# Use Training + Validation only.
# Keep Test completely separate.
analysis_df = df.filter(
    F.col("Dataset").isin("train", "validation")
)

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
    for field in analysis_df.schema.fields
    if isinstance(field.dataType, NumericType)
    and field.name not in excluded_cols
]

print("\n======DATA INFORMATION======")
print("Analysis rows:", analysis_df.count())
print("Number of features:", len(feature_cols))
print("Features:", feature_cols)

# 3. FEATURE-TARGET CORRELATION

print("\n======FEATURE-TARGET CORRELATION======")

target_correlations = []

for feature in feature_cols:
    corr_value = analysis_df.stat.corr(
        feature,
        target_col
    )

    if corr_value is not None:
        target_correlations.append(
            (feature, float(corr_value), abs(float(corr_value)))
        )

target_corr_df = spark.createDataFrame(
    target_correlations,
    ["Feature", "Correlation", "Absolute_Correlation"]
)

target_corr_df = target_corr_df.orderBy(
    F.desc("Absolute_Correlation")
)

target_corr_df.show(34, truncate=False)

# Save results
target_corr_df.coalesce(1).write.mode("overwrite").option(
    "header", True
).csv("/app/output/feature_target_correlation")

# 4. FEATURE-FEATURE CORRELATION

print("\n=======FEATURE-FEATURE CORRELATION======")

feature_pairs = []

for feature_a, feature_b in combinations(feature_cols, 2):
    corr_value = analysis_df.stat.corr(
        feature_a,
        feature_b
    )

    if corr_value is not None:
        feature_pairs.append(
            (
                feature_a,
                feature_b,
                float(corr_value),
                abs(float(corr_value))
            )
        )

pair_corr_df = spark.createDataFrame(
    feature_pairs,
    [
        "Feature_1",
        "Feature_2",
        "Correlation",
        "Absolute_Correlation"
    ]
)

pair_corr_df = pair_corr_df.orderBy(
    F.desc("Absolute_Correlation")
)

print("\nTop 30 highly correlated feature pairs:")
pair_corr_df.show(30, truncate=False)

# Identify pairs with absolute correlation >= 0.85
high_corr_df = pair_corr_df.filter(
    F.col("Absolute_Correlation") >= 0.85
)

print("\n======HIGHLY CORRELATED PAIRS (>= 0.85)======")
print("Number of highly correlated pairs:", high_corr_df.count())

high_corr_df.show(100, truncate=False)

# Save results
pair_corr_df.coalesce(1).write.mode("overwrite").option(
    "header", True
).csv("/app/output/feature_feature_correlation")

high_corr_df.coalesce(1).write.mode("overwrite").option(
    "header", True
).csv("/app/output/high_correlation_pairs")

print("\nFeature analysis completed!")
print("Results saved in /app/output/")

spark.stop()
