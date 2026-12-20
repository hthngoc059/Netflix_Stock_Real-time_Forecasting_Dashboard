import ast
import os
import sys
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config as base_config

CONFIGS_DIR = PROJECT_ROOT / "configs"
MODELS_DIR = PROJECT_ROOT / "models"
BEST_MODEL_DIR = MODELS_DIR / "best_model"
BEST_MODEL_METADATA_PATH = MODELS_DIR / "best_model_metadata.json"

OUTPUT_DIR = PROJECT_ROOT / "output"
PREDICTIONS_PARQUET_DIR = OUTPUT_DIR / "predictions_parquet"
PREDICTIONS_JSON_DIR = OUTPUT_DIR / "predictions_json"
ALERTS_PARQUET_DIR = OUTPUT_DIR / "alerts_parquet"
ALERTS_JSON_DIR = OUTPUT_DIR / "alerts_json"
MODEL_COMPARISON_CSV = OUTPUT_DIR / "model_comparison.csv"
MODEL_COMPARISON_JSON = OUTPUT_DIR / "model_comparison.json"
BACKTEST_RESULTS_CSV = OUTPUT_DIR / "backtest_results.csv"
BACKTEST_SUMMARY_JSON = OUTPUT_DIR / "backtest_summary.json"

CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
STREAMING_CHECKPOINT_DIR = CHECKPOINTS_DIR / "spark_streaming"
STREAMING_CACHE_DIR = base_config.DATA_DIR / "streaming_cache"
STREAMING_CACHE_PARQUET = STREAMING_CACHE_DIR / "history.parquet"


def _parse_scalar(val: str) -> Any:
    val = val.strip()
    if not val:
        return ""
    if val.lower() == "true":
        return True
    if val.lower() == "false":
        return False
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    if val.startswith("[") and val.endswith("]"):
        return ast.literal_eval(val)
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def _fallback_yaml_load(text: str) -> Dict[str, Any]:
    """Minimal YAML parser for flat/2-level configs when PyYAML is absent."""
    root: Dict[str, Any] = {}
    current_section = None
    current_list_key = None

    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()

        if indent == 0 and stripped.endswith(":"):
            key = stripped[:-1].strip()
            if key in ("features",):
                root[key] = []
                current_section = None
                current_list_key = key
            else:
                root[key] = {}
                current_section = key
                current_list_key = None
        elif stripped.startswith("- "):
            item = _parse_scalar(stripped[2:])
            if current_list_key is not None:
                root[current_list_key].append(item)
            elif current_section is not None and isinstance(root[current_section], list):
                root[current_section].append(item)
        elif ":" in stripped:
            k, v = stripped.split(":", 1)
            k = k.strip()
            v = v.strip()
            target = root[current_section] if (indent > 0 and current_section) else root
            if not v:
                target[k] = []
                current_list_key = k if target is root else None
            else:
                target[k] = _parse_scalar(v)
                current_list_key = None

    return root


def load_yaml_config(filename: str) -> Dict[str, Any]:
    path = CONFIGS_DIR / filename
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    try:
        import yaml
        return yaml.safe_load(text) or {}
    except ImportError:
        return _fallback_yaml_load(text)


def get_spark_config() -> Dict[str, Any]:
    cfg = load_yaml_config("spark_config.yaml")
    spark_cfg = cfg.setdefault("spark", {})
    stream_cfg = cfg.setdefault("streaming", {})

    spark_cfg["master"] = os.getenv("SPARK_MASTER", spark_cfg.get("master", "local[*]"))
    spark_cfg["driver_memory"] = os.getenv("SPARK_DRIVER_MEMORY", spark_cfg.get("driver_memory", "2g"))
    spark_cfg["executor_memory"] = os.getenv("SPARK_EXECUTOR_MEMORY", spark_cfg.get("executor_memory", "2g"))
    spark_cfg["shuffle_partitions"] = int(os.getenv("SPARK_SHUFFLE_PARTITIONS", spark_cfg.get("shuffle_partitions", 8)))
    spark_cfg["kafka_package"] = os.getenv(
        "SPARK_KAFKA_PACKAGE",
        spark_cfg.get("kafka_package", "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.7"),
    )
    stream_cfg["trigger_interval_seconds"] = int(
        os.getenv("STREAM_TRIGGER_SECONDS", stream_cfg.get("trigger_interval_seconds", 10))
    )
    return cfg


def get_kafka_config() -> Dict[str, Any]:
    cfg = load_yaml_config("kafka_config.yaml")
    kafka_cfg = cfg.setdefault("kafka", {})
    prod_cfg = cfg.setdefault("producer", {})

    kafka_cfg["bootstrap_servers"] = os.getenv(
        "KAFKA_BOOTSTRAP_SERVERS", kafka_cfg.get("bootstrap_servers", "localhost:9092")
    )
    kafka_cfg["topic"] = os.getenv("KAFKA_TOPIC", kafka_cfg.get("topic", "nflx-stock-stream"))
    kafka_cfg["num_partitions"] = int(os.getenv("KAFKA_NUM_PARTITIONS", kafka_cfg.get("num_partitions", 3)))
    kafka_cfg["replication_factor"] = int(os.getenv("KAFKA_REPLICATION_FACTOR", kafka_cfg.get("replication_factor", 1)))

    prod_cfg["ticker"] = os.getenv("NFLX_TICKER", prod_cfg.get("ticker", base_config.TICKER))
    prod_cfg["poll_interval_seconds"] = int(
        os.getenv("PRODUCER_POLL_INTERVAL", prod_cfg.get("poll_interval_seconds", 15))
    )
    return cfg


def get_model_config() -> Dict[str, Any]:
    return load_yaml_config("model_config.yaml")
