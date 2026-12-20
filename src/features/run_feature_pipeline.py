import argparse
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from config import CLEAN_DATA_PATH, DATE_COLUMN, FEATURED_DATA_PATH
from src.features.feature_pipeline import build_features
from src.utils.logger import get_logger
from src.utils.spark_session import get_spark_session

logger = get_logger(__name__)

CANONICAL_OHLCV_COLS = ["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]


def normalize_ohlcv_schema(df: DataFrame) -> DataFrame:
    if "Adj Close" not in df.columns:
        df = df.withColumn("Adj Close", F.col("Close"))

    return (
        df.withColumn(DATE_COLUMN, F.to_date(F.col(DATE_COLUMN)))
        .withColumn("Open", F.col("Open").cast("double"))
        .withColumn("High", F.col("High").cast("double"))
        .withColumn("Low", F.col("Low").cast("double"))
        .withColumn("Close", F.col("Close").cast("double"))
        .withColumn("Adj Close", F.col("Adj Close").cast("double"))
        .withColumn("Volume", F.col("Volume").cast("long"))
        .select(CANONICAL_OHLCV_COLS)
    )


def prepare_streaming_features(
    history_df: Optional[DataFrame],
    new_df: DataFrame,
    max_history: int = 60,
    max_gap_days: int = 45,
) -> tuple[DataFrame, DataFrame]:
    """Combine lookback history with new rows and apply shared build_features()."""
    new_norm = normalize_ohlcv_schema(new_df)
    new_dates = [r[0] for r in new_norm.select(DATE_COLUMN).distinct().collect()]
    if not new_dates:
        empty_hist = normalize_ohlcv_schema(history_df) if history_df is not None else new_norm
        return new_norm.limit(0), empty_hist

    if history_df is not None:
        hist_norm = normalize_ohlcv_schema(history_df)
        hist_max_row = hist_norm.agg(F.max(DATE_COLUMN)).first()
        hist_max_date = hist_max_row[0] if hist_max_row else None
        new_min_date = min(new_dates)

        # Reset stale history if stream jumps across a multi-month gap (e.g., 2022 CSV to live API)
        if hist_max_date is not None and (new_min_date - hist_max_date).days > max_gap_days:
            logger.warning(
                "Detected %d-day gap (%s -> %s); resetting stale streaming history.",
                (new_min_date - hist_max_date).days,
                hist_max_date,
                new_min_date,
            )
            combined = new_norm
        else:
            combined = hist_norm.unionByName(new_norm)
    else:
        combined = new_norm

    # Deduplicate by Date preferring incoming stream rows on conflict
    dedup_w = Window.partitionBy(DATE_COLUMN).orderBy(F.desc("_priority"))
    if history_df is not None and "hist_norm" in locals() and combined is not new_norm:
        tagged_hist = hist_norm.withColumn("_priority", F.lit(0))
        tagged_new = new_norm.withColumn("_priority", F.lit(1))
        combined = (
            tagged_hist.unionByName(tagged_new)
            .withColumn("_rn", F.row_number().over(dedup_w))
            .filter(F.col("_rn") == 1)
            .drop("_rn", "_priority")
        )
    else:
        combined = combined.dropDuplicates([DATE_COLUMN])

    updated_history = (
        combined.orderBy(F.desc(DATE_COLUMN))
        .limit(max_history)
        .orderBy(DATE_COLUMN)
    )
    featured_all = build_features(updated_history)
    scored_target = featured_all.filter(F.col(DATE_COLUMN).isin(new_dates)).orderBy(DATE_COLUMN)
    return scored_target, updated_history


def run_feature_pipeline(
    spark: SparkSession,
    input_path: str = str(CLEAN_DATA_PATH),
    output_path: str = str(FEATURED_DATA_PATH),
) -> DataFrame:
    logger.info("Loading cleaned dataset from %s", input_path)
    cleaned_df = spark.read.parquet(input_path)
    featured_df = build_features(cleaned_df.orderBy(DATE_COLUMN))

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    featured_df.write.mode("overwrite").parquet(output_path)
    logger.info("Saved featured dataset (%d rows) to %s", featured_df.count(), output_path)
    return featured_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build technical and lag features dataset.")
    parser.add_argument("--input", default=str(CLEAN_DATA_PATH), help="Cleaned Parquet path")
    parser.add_argument("--output", default=str(FEATURED_DATA_PATH), help="Featured Parquet path")
    args = parser.parse_args()

    spark = get_spark_session("NetflixFeatureEngineering")
    try:
        run_feature_pipeline(spark, args.input, args.output)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
