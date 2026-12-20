import argparse
import json
import sys
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark.ml import PipelineModel
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from config import DATE_COLUMN, TICKER
from src.features.run_feature_pipeline import prepare_streaming_features
from src.streaming.alert_system import detect_alerts
from src.streaming.schemas import get_kafka_spark_schema
from src.utils.config_loader import (
    ALERTS_JSON_DIR,
    ALERTS_PARQUET_DIR,
    BEST_MODEL_DIR,
    BEST_MODEL_METADATA_PATH,
    PREDICTIONS_JSON_DIR,
    PREDICTIONS_PARQUET_DIR,
    STREAMING_CACHE_PARQUET,
    STREAMING_CHECKPOINT_DIR,
    get_kafka_config,
    get_spark_config,
)
from src.utils.logger import get_logger
from src.utils.spark_session import get_spark_session

logger = get_logger(__name__)

OUTPUT_COLUMNS = [
    "Date",
    "Symbol",
    "Source",
    "Stream_Timestamp",
    "Open",
    "High",
    "Low",
    "Close",
    "Adj Close",
    "Volume",
    "Log_Return",
    "SMA_5",
    "SMA_10",
    "SMA_20",
    "RSI_14",
    "STOCH_K_14",
    "STOCH_D_3",
    "Bollinger_Middle",
    "Bollinger_Upper",
    "Bollinger_Lower",
    "Rolling_Volatility_5",
    "Rolling_Volatility_21",
    "Volume_Ratio_20",
    "Predicted_Return",
    "Predicted_Close",
    "Predicted_Change_Pct",
    "Model_Name",
    "Alert_Triggered",
    "Alert_Level",
    "Alert_Types",
    "Alert_Message",
    "Processed_At",
]


def _load_model_name(metadata_path: Path = BEST_MODEL_METADATA_PATH) -> str:
    if metadata_path.exists():
        data = json.loads(metadata_path.read_text(encoding="utf-8"))
        return str(data.get("best_model_name", "SparkML_PipelineModel"))
    return "SparkML_PipelineModel"


def _read_history_cache(spark: SparkSession, cache_path: Path) -> Optional[DataFrame]:
    if not cache_path.exists():
        return None
    df = spark.read.parquet(str(cache_path))
    rows = df.collect()
    if not rows:
        return None
    # Materialize in memory to avoid Spark lazy read-during-overwrite conflicts
    return spark.createDataFrame(rows, schema=df.schema)


def _write_history_cache(spark: SparkSession, history_df: DataFrame, cache_path: Path) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    rows = history_df.collect()
    if not rows:
        return
    materialized = spark.createDataFrame(rows, schema=history_df.schema)
    materialized.write.mode("overwrite").parquet(str(cache_path))


def score_micro_batch(
    spark: SparkSession,
    batch_df: DataFrame,
    model: PipelineModel,
    model_name: str,
    cache_path: Path = STREAMING_CACHE_PARQUET,
    max_history: int = 60,
    min_history_rows: int = 22,
    max_gap_days: int = 45,
) -> Optional[DataFrame]:
    if batch_df.rdd.isEmpty():
        return None

    incoming = (
        batch_df.withColumn(DATE_COLUMN, F.to_date(F.col("date")))
        .withColumn("Symbol", F.coalesce(F.col("symbol"), F.lit(TICKER)))
        .withColumn("Source", F.coalesce(F.col("source"), F.lit("kafka")))
        .withColumn("Stream_Timestamp", F.col("timestamp"))
        .withColumn("Open", F.col("open").cast("double"))
        .withColumn("High", F.col("high").cast("double"))
        .withColumn("Low", F.col("low").cast("double"))
        .withColumn("Close", F.col("close").cast("double"))
        .withColumn("Adj Close", F.coalesce(F.col("adj_close"), F.col("close")).cast("double"))
        .withColumn("Volume", F.col("volume").cast("long"))
        .filter(F.col(DATE_COLUMN).isNotNull() & (F.col("Close") > 0))
    )
    if incoming.rdd.isEmpty():
        return None

    meta_lookup = (
        incoming.select(DATE_COLUMN, "Symbol", "Source", "Stream_Timestamp")
        .dropDuplicates([DATE_COLUMN])
    )
    ohlcv_incoming = incoming.select(DATE_COLUMN, "Open", "High", "Low", "Close", "Adj Close", "Volume")

    history_df = _read_history_cache(spark, cache_path)
    scored_features, updated_history = prepare_streaming_features(
        history_df=history_df,
        new_df=ohlcv_incoming,
        max_history=max_history,
        max_gap_days=max_gap_days,
    )
    _write_history_cache(spark, updated_history, cache_path)

    hist_count = updated_history.count()
    if hist_count < min_history_rows:
        logger.info("Buffering history cache (%d/%d rows); waiting for full indicator window.", hist_count, min_history_rows)
        return None

    featured_valid = scored_features.dropna(
        subset=["Log_Return", "SMA_20", "RSI_14", "STOCH_D_3", "Rolling_Volatility_21", "Volume_Ratio_20", "Return_Lag_5"]
    )
    if featured_valid.rdd.isEmpty():
        return None

    pred_df = model.transform(featured_valid)
    pred_df = (
        pred_df.join(meta_lookup, on=DATE_COLUMN, how="left")
        .withColumn("Predicted_Return", F.least(F.greatest(F.col("prediction"), F.lit(-0.5)), F.lit(0.5)))
        .withColumn("Predicted_Close", F.col("Close") * F.exp(F.col("Predicted_Return")))
        .withColumn("Predicted_Change_Pct", (F.col("Predicted_Close") - F.col("Close")) / F.col("Close"))
        .withColumn("Model_Name", F.lit(model_name))
        .withColumn("Processed_At", F.date_format(F.current_timestamp(), "yyyy-MM-dd'T'HH:mm:ss'Z'"))
    )

    alerted_df = detect_alerts(pred_df)
    return alerted_df.select([c for c in OUTPUT_COLUMNS if c in alerted_df.columns]).orderBy(DATE_COLUMN)


def run_streaming(
    source: str = "kafka",
    bootstrap_servers: Optional[str] = None,
    topic: Optional[str] = None,
    input_dir: Optional[str] = None,
    model_dir: str = str(BEST_MODEL_DIR),
    trigger_once: bool = False,
) -> None:
    spark_cfg = get_spark_config()
    stream_cfg = spark_cfg.get("streaming", {})
    kafka_cfg = get_kafka_config()["kafka"]

    bootstrap_servers = bootstrap_servers or kafka_cfg["bootstrap_servers"]
    topic = topic or kafka_cfg["topic"]

    if not Path(model_dir).exists():
        raise FileNotFoundError(f"Saved Spark PipelineModel not found at {model_dir}. Run src.training.train first.")

    spark = get_spark_session("NetflixRealTimeForecastingStream", with_kafka=(source == "kafka"))
    model = PipelineModel.load(model_dir)
    model_name = _load_model_name()
    logger.info("Loaded Spark PipelineModel (%s) from %s", model_name, model_dir)

    msg_schema = get_kafka_spark_schema()
    if source == "kafka":
        raw_stream = (
            spark.readStream.format("kafka")
            .option("kafka.bootstrap.servers", bootstrap_servers)
            .option("subscribe", topic)
            .option("startingOffsets", kafka_cfg.get("starting_offsets", "latest"))
            .option("maxOffsetsPerTrigger", str(stream_cfg.get("max_offsets_per_trigger", 50)))
            .option("failOnDataLoss", "false")
            .load()
        )
        parsed_stream = raw_stream.select(
            F.from_json(F.col("value").cast("string"), msg_schema).alias("data")
        ).select("data.*")
    else:
        watch_dir = input_dir or str(PROJECT_ROOT / "data" / "streaming_input")
        Path(watch_dir).mkdir(parents=True, exist_ok=True)
        parsed_stream = spark.readStream.format("json").schema(msg_schema).load(watch_dir)

    for out_dir in (
        PREDICTIONS_PARQUET_DIR,
        PREDICTIONS_JSON_DIR,
        ALERTS_PARQUET_DIR,
        ALERTS_JSON_DIR,
        STREAMING_CHECKPOINT_DIR,
    ):
        out_dir.mkdir(parents=True, exist_ok=True)

    max_hist = int(stream_cfg.get("history_cache_size", 60))
    min_hist = int(stream_cfg.get("min_history_rows", 22))
    max_gap = int(stream_cfg.get("max_gap_days", 45))

    def _process_batch(batch_df: DataFrame, batch_id: int) -> None:
        result_df = score_micro_batch(
            spark=spark,
            batch_df=batch_df,
            model=model,
            model_name=model_name,
            max_history=max_hist,
            min_history_rows=min_hist,
            max_gap_days=max_gap,
        )
        if result_df is None:
            return

        result_df = result_df.cache()
        row_count = result_df.count()
        if row_count == 0:
            result_df.unpersist()
            return

        result_df.write.mode("append").parquet(str(PREDICTIONS_PARQUET_DIR))
        result_df.write.mode("append").json(str(PREDICTIONS_JSON_DIR))

        alerts_df = result_df.filter(F.col("Alert_Triggered"))
        alert_count = alerts_df.count()
        if alert_count > 0:
            alerts_df.write.mode("append").parquet(str(ALERTS_PARQUET_DIR))
            alerts_df.write.mode("append").json(str(ALERTS_JSON_DIR))

        logger.info("Batch %d -> scored %d rows, triggered %d alerts.", batch_id, row_count, alert_count)
        result_df.unpersist()

    writer = parsed_stream.writeStream.foreachBatch(_process_batch).option(
        "checkpointLocation", str(STREAMING_CHECKPOINT_DIR)
    )
    if trigger_once:
        query = writer.trigger(availableNow=True).start()
    else:
        trigger_sec = int(stream_cfg.get("trigger_interval_seconds", 10))
        query = writer.trigger(processingTime=f"{trigger_sec} seconds").start()

    query.awaitTermination()


def main() -> None:
    parser = argparse.ArgumentParser(description="Spark Structured Streaming forecast & alert pipeline.")
    parser.add_argument("--source", choices=["kafka", "file"], default="kafka")
    parser.add_argument("--bootstrap-servers", default=None)
    parser.add_argument("--topic", default=None)
    parser.add_argument("--input-dir", default=None, help="JSON input directory when --source file")
    parser.add_argument("--model-dir", default=str(BEST_MODEL_DIR))
    parser.add_argument("--trigger-once", action="store_true")
    args = parser.parse_args()

    run_streaming(
        source=args.source,
        bootstrap_servers=args.bootstrap_servers,
        topic=args.topic,
        input_dir=args.input_dir,
        model_dir=args.model_dir,
        trigger_once=args.trigger_once,
    )


if __name__ == "__main__":
    main()
