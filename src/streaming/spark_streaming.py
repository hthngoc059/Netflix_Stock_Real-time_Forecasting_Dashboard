import json
import os
import shutil
import sys
from pathlib import Path
from typing import List

from pyspark.ml import PipelineModel
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DateType, DoubleType, LongType, StringType, StructField, StructType

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.feature_pipeline import build_features
from src.streaming.alert_system import apply_alerts
from src.streaming.schemas import get_kafka_spark_schema, validate_stock_message  # ← M3 module
from src.utils.config_loader import (
    load_kafka_config,
    load_model_and_alert_config,
    load_spark_config,
)
from src.utils.logger import get_logger
from src.utils.spark_session import get_spark_session

logger = get_logger("spark_streaming")


KAFKA_MESSAGE_SCHEMA = get_kafka_spark_schema()

HISTORY_SCHEMA = StructType([
    StructField("Ticker", StringType(), True),
    StructField("Date", DateType(), True),
    StructField("Open", DoubleType(), True),
    StructField("High", DoubleType(), True),
    StructField("Low", DoubleType(), True),
    StructField("Close", DoubleType(), True),
    StructField("Adj Close", DoubleType(), True),
    StructField("Volume", LongType(), True),
    StructField("Event_Time", StringType(), True),
    StructField("Source", StringType(), True),
])

HISTORY_COLUMNS = [field.name for field in HISTORY_SCHEMA.fields]

OUTPUT_COLUMNS = [
    "Ticker",
    "Date",
    "Event_Time",
    "Source",
    "Batch_ID",
    "Processed_Time",
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "Log_Return",
    "SMA_5",
    "SMA_10",
    "SMA_20",
    "RSI_14",
    "STOCH_K_14",
    "STOCH_D_3",
    "Bollinger_Upper",
    "Bollinger_Middle",
    "Bollinger_Lower",
    "Rolling_Volatility_5",
    "Rolling_Volatility_21",
    "Volume_Ratio_20",
    "Predicted_Log_Return",
    "Predicted_Close",
    "Predicted_Change_Pct",
    "Predicted_Direction",
    "Alert_Flag",
    "Alert_Severity",
    "Alert_Types",
    "Alert_Message",
]


def _load_model_metadata(metadata_path: str) -> dict:
    with open(metadata_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _validate_batch_rows(df: DataFrame, batch_id: int) -> None:
    """Validate incoming Kafka messages bằng validate_stock_message (từ schemas.py M3)."""
    
    for row in df.select(
        "Ticker", "Date", "Open", "High", "Low", "Close", "Adj Close",
        "Volume", "Event_Time", "Source"
    ).collect():
        msg = row.asDict()
        try:
            validate_stock_message(msg)
        except ValueError as exc:
            logger.warning("Batch %d: bỏ qua message không hợp lệ: %s | row=%s", batch_id, exc, msg)


def _update_history_cache(
    spark: SparkSession,
    batch_df: DataFrame,
    cache_path: str,
    window_days: int,
) -> DataFrame:
    """Merge micro-batch quotes into the bounded rolling history cache cleanly."""
    incoming_df = batch_df.select(*HISTORY_COLUMNS).withColumn("_priority", F.lit(1))

    cache_dir = Path(cache_path)
    if cache_dir.exists() and any(cache_dir.glob("*.parquet")):
        cached_df = spark.read.parquet(cache_path).select(*HISTORY_COLUMNS).withColumn("_priority", F.lit(0))
        combined = cached_df.unionByName(incoming_df)
    else:
        combined = incoming_df

    dedup_window = Window.partitionBy("Date").orderBy(F.desc("Event_Time"), F.desc("_priority"))
    merged = (
        combined
        .withColumn("_rn", F.row_number().over(dedup_window))
        .filter(F.col("_rn") == 1)
        .drop("_rn", "_priority")
        .orderBy(F.desc("Date"))
        .limit(window_days)
        .orderBy(F.asc("Date"))
    )

    
    rows = merged.collect()
    history_df = spark.createDataFrame(rows, schema=HISTORY_SCHEMA)

    tmp_path = f"{cache_path}_tmp"
    if Path(tmp_path).exists():
        shutil.rmtree(tmp_path, ignore_errors=True)
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    history_df.coalesce(1).write.mode("overwrite").parquet(tmp_path)
    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)
    os.replace(tmp_path, cache_path)

    return history_df


def run_streaming_pipeline() -> None:
    kafka_cfg = load_kafka_config()
    spark_cfg = load_spark_config()
    model_alert_cfg = load_model_and_alert_config()

    metadata = _load_model_metadata(model_alert_cfg["model"]["metadata_path"])
    feature_cols: List[str] = metadata["features"]
    prediction_col: str = metadata["prediction_column"]
    model_path: str = model_alert_cfg["model"]["model_path"]
    alert_cfg = model_alert_cfg["alerts"]

    for out_dir in [
        spark_cfg["checkpoint_dir"],
        spark_cfg["output_predictions_parquet"],
        spark_cfg["output_predictions_json"],
        spark_cfg["output_alerts_parquet"],
        spark_cfg["output_alerts_json"],
    ]:
        Path(out_dir).mkdir(parents=True, exist_ok=True)

    spark = get_spark_session(spark_cfg["app_name"], spark_cfg["master"])
    model = PipelineModel.load(model_path)
    logger.info("Loaded PipelineModel (%s, %d features) from %s", metadata["model_name"], len(feature_cols), model_path)

    raw_stream = (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", kafka_cfg["bootstrap_servers"])
        .option("subscribe", kafka_cfg["topic"])
        .option("startingOffsets", kafka_cfg["starting_offsets"])
        .option("maxOffsetsPerTrigger", spark_cfg["max_offsets_per_trigger"])
        .option("failOnDataLoss", "false")
        .load()
    )

    parsed_stream = (
        raw_stream
        .selectExpr("CAST(value AS STRING) AS json_str")
        .select(F.from_json(F.col("json_str"), KAFKA_MESSAGE_SCHEMA).alias("data"))
        .select("data.*")
        .filter(F.col("Date").isNotNull() & F.col("Close").isNotNull())
        .withColumn("Date", F.to_date(F.col("Date"), "yyyy-MM-dd"))
        .withColumn("Adj Close", F.coalesce(F.col("Adj Close"), F.col("Close")))
    )

    def process_micro_batch(batch_df: DataFrame, batch_id: int) -> None:
        if batch_df.isEmpty():
            return

        
        _validate_batch_rows(batch_df, batch_id)

        dedup_w = Window.partitionBy("Date").orderBy(F.desc("Event_Time"))
        latest_batch = (
            batch_df
            .withColumn("_rn", F.row_number().over(dedup_w))
            .filter(F.col("_rn") == 1)
            .drop("_rn")
            .cache()
        )
        try:
            batch_dates = [row["Date"] for row in latest_batch.select("Date").collect()]
            if not batch_dates:
                return

            history_df = _update_history_cache(
                spark=spark,
                batch_df=latest_batch,
                cache_path=spark_cfg["streaming_cache_path"],
                window_days=spark_cfg["history_window_days"],
            )

            featured_df = build_features(history_df)
            target_df = featured_df.filter(F.col("Date").isin(batch_dates))
            valid_df = target_df.dropna(subset=feature_cols).filter(F.col("Close") > 0)

            if valid_df.isEmpty():
                logger.info(
                    "Batch %d: warming up rolling indicators (%d cached trading days).",
                    batch_id,
                    history_df.count(),
                )
                return

            preds = model.transform(valid_df)
            enriched = (
                preds
                .withColumn("Predicted_Log_Return", F.col(prediction_col))
                .withColumn("Predicted_Close", F.col("Close") * F.exp(F.col(prediction_col)))
                .withColumn("Predicted_Change_Pct", (F.exp(F.col(prediction_col)) - F.lit(1.0)) * F.lit(100.0))
                .withColumn(
                    "Predicted_Direction",
                    F.when(F.col(prediction_col) > 0, F.lit("UP"))
                    .when(F.col(prediction_col) < 0, F.lit("DOWN"))
                    .otherwise(F.lit("FLAT")),
                )
                .withColumn("Batch_ID", F.lit(int(batch_id)))
                .withColumn("Processed_Time", F.date_format(F.current_timestamp(), "yyyy-MM-dd'T'HH:mm:ss'Z'"))
            )

            alerted = apply_alerts(enriched, alert_cfg).select(*OUTPUT_COLUMNS).cache()
            try:
                pred_count = alerted.count()
                alerted.write.mode("append").parquet(spark_cfg["output_predictions_parquet"])
                alerted.write.mode("append").json(spark_cfg["output_predictions_json"])

                alerts_only = alerted.filter(F.col("Alert_Flag") == True)  # noqa: E712
                alert_count = alerts_only.count()
                if alert_count > 0:
                    alerts_only.write.mode("append").parquet(spark_cfg["output_alerts_parquet"])
                    alerts_only.write.mode("append").json(spark_cfg["output_alerts_json"])

                logger.info(
                    "Batch %d processed: %d prediction(s), %d alert(s) written.",
                    batch_id,
                    pred_count,
                    alert_count,
                )
            finally:
                alerted.unpersist()
        finally:
            latest_batch.unpersist()

    query = (
        parsed_stream.writeStream
        .foreachBatch(process_micro_batch)
        .option("checkpointLocation", spark_cfg["checkpoint_dir"])
        .trigger(processingTime=spark_cfg["trigger_interval"])
        .start()
    )

    logger.info(
        "Spark Structured Streaming started (topic=%s, bootstrap=%s).",
        kafka_cfg["topic"],
        kafka_cfg["bootstrap_servers"],
    )
    query.awaitTermination()


if __name__ == "__main__":
    run_streaming_pipeline()