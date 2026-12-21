from typing import Dict, Optional

import os
import sys
os.environ["JAVA_HOME"] = r"C:\Program Files\Java\jdk-17"
os.environ["PATH"] = r"C:\Program Files\Java\jdk-17\bin;" + os.environ.get("PATH", "")
os.environ["HADOOP_HOME"] = os.path.expanduser(r"~\winutils")
os.environ["hadoop.home.dir"] = os.path.expanduser(r"~\winutils")
os.environ["PATH"] = os.path.expanduser(r"~\winutils\bin") + ";" + os.environ.get("PATH", "")

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession

from src.utils.config_loader import get_spark_config


def get_spark_session(
    app_name: Optional[str] = None,
    with_kafka: bool = False,
    extra_configs: Optional[Dict[str, str]] = None,
) -> SparkSession:
    cfg = get_spark_config()
    spark_cfg = cfg["spark"]

    builder = (
        SparkSession.builder
        .appName(app_name or spark_cfg.get("app_name", "NetflixStockForecasting"))
        .master(spark_cfg.get("master", "local[*]"))
        .config("spark.driver.memory", spark_cfg.get("driver_memory", "2g"))
        .config("spark.executor.memory", spark_cfg.get("executor_memory", "2g"))
        .config("spark.sql.shuffle.partitions", str(spark_cfg.get("shuffle_partitions", 8)))
        .config("spark.sql.adaptive.enabled", str(spark_cfg.get("adaptive_enabled", True)).lower())
        .config("spark.serializer", spark_cfg.get("serializer", "org.apache.spark.serializer.KryoSerializer"))
        .config("spark.sql.session.timeZone", spark_cfg.get("timezone", "UTC"))
    )

    if with_kafka:
        kafka_pkg = spark_cfg.get("kafka_package")
        if kafka_pkg:
            builder = builder.config("spark.jars.packages", kafka_pkg)

    if extra_configs:
        for k, v in extra_configs.items():
            builder = builder.config(k, v)

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    return spark
