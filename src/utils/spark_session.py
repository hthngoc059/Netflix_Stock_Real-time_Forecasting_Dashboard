import os
import sys
from typing import Optional

from pyspark.sql import SparkSession

from src.utils.config_loader import load_spark_config


def get_spark_session(app_name: Optional[str] = None, master: Optional[str] = None) -> SparkSession:
    cfg = load_spark_config()
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    builder = (
        SparkSession.builder
        .appName(app_name or cfg["app_name"])
        .master(master or cfg["master"])
        .config("spark.sql.shuffle.partitions", str(cfg["shuffle_partitions"]))
        .config("spark.sql.adaptive.enabled", str(cfg["adaptive_enabled"]).lower())
        .config("spark.driver.memory", cfg["driver_memory"])
        .config("spark.executor.memory", cfg["executor_memory"])
        .config("spark.sql.streaming.forceDeleteTempCheckpointLocation", "true")
    )

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel(cfg["log_level"])
    return spark
