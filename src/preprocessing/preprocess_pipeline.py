import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from config import CLEAN_DATA_PATH, DATE_COLUMN, PRICE_COLUMNS, RAW_DATA_PATH, VOLUME_COLUMN
from src.utils.logger import get_logger
from src.utils.spark_session import get_spark_session

logger = get_logger(__name__)


def preprocess_stock_df(df: DataFrame) -> DataFrame:
    """Clean OHLCV data: parse dates, deduplicate, impute gaps, and apply split/dividend adjustment."""
    df = df.withColumn(DATE_COLUMN, F.to_date(F.col(DATE_COLUMN)))
    df = df.filter(F.col(DATE_COLUMN).isNotNull())

    for col_name in PRICE_COLUMNS + ["Adj Close"]:
        if col_name in df.columns:
            df = df.withColumn(col_name, F.col(col_name).cast("double"))

    if VOLUME_COLUMN in df.columns:
        df = df.withColumn(VOLUME_COLUMN, F.col(VOLUME_COLUMN).cast("long"))

    # Keep one record per trading date before window operations
    dedup_window = Window.partitionBy(DATE_COLUMN).orderBy(F.desc(VOLUME_COLUMN))
    df = (
        df.withColumn("_rn", F.row_number().over(dedup_window))
        .filter(F.col("_rn") == 1)
        .drop("_rn")
    )

    ordered_window = Window.orderBy(DATE_COLUMN).rowsBetween(Window.unboundedPreceding, 0)
    for col_name in PRICE_COLUMNS + (["Adj Close"] if "Adj Close" in df.columns else []):
        df = df.withColumn(col_name, F.last(F.col(col_name), ignorenulls=True).over(ordered_window))

    df = df.filter(F.col("Close").isNotNull() & (F.col("Close") > 0))
    df = df.withColumn(
        VOLUME_COLUMN,
        F.when(F.col(VOLUME_COLUMN).isNull() | (F.col(VOLUME_COLUMN) < 0), F.lit(0)).otherwise(F.col(VOLUME_COLUMN)),
    )

    # Adjust OHLC prices when Adj Close diverges from Close due to splits/dividends
    if "Adj Close" in df.columns:
        df = df.withColumn(
            "_adj_factor",
            F.when(
                (F.col("Adj Close").isNotNull()) & (F.col("Adj Close") > 0) & (F.col("Close") > 0),
                F.col("Adj Close") / F.col("Close"),
            ).otherwise(F.lit(1.0)),
        )
        for col_name in PRICE_COLUMNS:
            df = df.withColumn(col_name, F.col(col_name) * F.col("_adj_factor"))
        df = df.drop("_adj_factor")

    # Enforce OHLC bounds
    df = (
        df.withColumn("High", F.greatest(F.col("High"), F.col("Open"), F.col("Close")))
        .withColumn("Low", F.least(F.col("Low"), F.col("Open"), F.col("Close")))
        .orderBy(DATE_COLUMN)
    )
    return df


def run_preprocessing(
    spark: SparkSession,
    input_path: str = str(RAW_DATA_PATH),
    output_path: str = str(CLEAN_DATA_PATH),
) -> DataFrame:
    logger.info("Loading raw dataset from %s", input_path)
    raw_df = spark.read.csv(input_path, header=True, inferSchema=True)
    cleaned_df = preprocess_stock_df(raw_df)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.write.mode("overwrite").parquet(output_path)
    logger.info("Saved cleaned dataset (%d rows) to %s", cleaned_df.count(), output_path)
    return cleaned_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Netflix stock data preprocessing.")
    parser.add_argument("--input", default=str(RAW_DATA_PATH), help="Raw CSV path")
    parser.add_argument("--output", default=str(CLEAN_DATA_PATH), help="Cleaned Parquet path")
    args = parser.parse_args()

    spark = get_spark_session("NetflixDataPreprocessing")
    try:
        run_preprocessing(spark, args.input, args.output)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
