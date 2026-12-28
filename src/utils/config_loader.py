"""Configuration helpers used by the Kafka producer and topic admin script."""

import ast
import os
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = PROJECT_ROOT / "configs"


def _parse_scalar(value: str) -> Any:
    value = value.strip()
    if not value:
        return ""
    if value.lower() == "true":
        return True
    if value.lower() == "false":
        return False
    if (value.startswith('"') and value.endswith('"')) or (
        value.startswith("'") and value.endswith("'")
    ):
        return value[1:-1]
    if value.startswith("[") and value.endswith("]"):
        return ast.literal_eval(value)
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def _fallback_yaml_load(text: str) -> Dict[str, Any]:
    """Read the flat two-level YAML used by kafka_config.yaml without PyYAML."""
    root: Dict[str, Any] = {}
    section: str | None = None
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if indent == 0 and stripped.endswith(":"):
            section = stripped[:-1].strip()
            root[section] = {}
            continue
        if ":" in stripped and section is not None:
            key, value = stripped.split(":", 1)
            root[section][key.strip()] = _parse_scalar(value)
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


def get_kafka_config() -> Dict[str, Any]:
    cfg = load_yaml_config("kafka_config.yaml")
    kafka_cfg = cfg.setdefault("kafka", {})
    producer_cfg = cfg.setdefault("producer", {})

    kafka_cfg["bootstrap_servers"] = os.getenv(
        "KAFKA_BOOTSTRAP_SERVERS", kafka_cfg.get("bootstrap_servers", "localhost:9092")
    )
    kafka_cfg["topic"] = os.getenv("KAFKA_TOPIC", kafka_cfg.get("topic", "nflx-stock-stream"))
    kafka_cfg["num_partitions"] = int(
        os.getenv("KAFKA_NUM_PARTITIONS", kafka_cfg.get("num_partitions", 3))
    )
    kafka_cfg["replication_factor"] = int(
        os.getenv("KAFKA_REPLICATION_FACTOR", kafka_cfg.get("replication_factor", 1))
    )

    producer_cfg["ticker"] = os.getenv("NFLX_TICKER", producer_cfg.get("ticker", "NFLX"))
    producer_cfg["poll_interval_seconds"] = int(
        os.getenv("PRODUCER_POLL_INTERVAL", producer_cfg.get("poll_interval_seconds", 15))
    )
    return cfg
