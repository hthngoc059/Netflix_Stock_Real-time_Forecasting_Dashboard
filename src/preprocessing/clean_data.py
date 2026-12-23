from pyspark.sql import SparkSession
from pyspark.sql.functions import col

def clean_data(spark, input_path, output_path):

    # 1. Load raw dataset
    df = spark.read.csv(
        input_path,
        header=True,
        inferSchema=True
    )

    # 2. Sort data chronologically
    df = df.orderBy("Date")

    # 3. Save cleaned dataset
    df.write \
        .mode("overwrite") \
        .parquet(output_path)

    return df


if __name__ == "__main__":

    spark = (
        SparkSession.builder
        .appName("NetflixDataPreprocessing")
        .getOrCreate()
    )

    cleaned_df = clean_data(
        spark,
        "/app/data/raw/NFLX.csv",
        "/app/data/processed/cleaned_data.parquet"
    )

    cleaned_df.show(10)

    spark.stop()