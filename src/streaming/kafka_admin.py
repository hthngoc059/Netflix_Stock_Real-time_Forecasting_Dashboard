import argparse
import sys
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config_loader import get_kafka_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _get_admin_client(bootstrap_servers: str):
    from kafka.admin import KafkaAdminClient
    return KafkaAdminClient(bootstrap_servers=bootstrap_servers, client_id="netflix-kafka-admin")


def ensure_topic(
    bootstrap_servers: str,
    topic: str,
    num_partitions: int = 3,
    replication_factor: int = 1,
) -> None:
    from kafka.admin import NewTopic
    from kafka.errors import TopicAlreadyExistsError

    admin = _get_admin_client(bootstrap_servers)
    try:
        if topic not in admin.list_topics():
            new_topic = NewTopic(
                name=topic,
                num_partitions=num_partitions,
                replication_factor=replication_factor,
            )
            try:
                admin.create_topics(new_topics=[new_topic], validate_only=False)
            except TopicAlreadyExistsError:
                pass
            else:
                logger.info(
                    "Created Kafka topic '%s' (partitions=%d, replication=%d).",
                    topic,
                    num_partitions,
                    replication_factor,
                )
                return

        details = admin.describe_topics([topic])
        partitions = details[0]["partitions"] if details else []
        # kafka-python versions use different names for the replica list.
        replica_counts = [
            len(partition.get("replica_nodes", partition.get("replicas", [])))
            for partition in partitions
        ]
        if len(partitions) != num_partitions or any(
            count != replication_factor for count in replica_counts
        ):
            raise RuntimeError(
                f"Topic {topic!r}: expected {num_partitions} partitions with "
                f"{replication_factor} replicas each, found {len(partitions)} "
                f"partitions with replica counts {replica_counts}"
            )
        logger.info("Kafka topic '%s' already exists with the requested settings.", topic)
    finally:
        admin.close()


def list_topics(bootstrap_servers: str) -> List[str]:
    admin = _get_admin_client(bootstrap_servers)
    try:
        topics = sorted(admin.list_topics())
        logger.info("Available Kafka topics: %s", topics)
        return topics
    finally:
        admin.close()


def describe_topic(bootstrap_servers: str, topic: str) -> dict:
    admin = _get_admin_client(bootstrap_servers)
    try:
        details = admin.describe_topics([topic])
        logger.info("Topic details for '%s': %s", topic, details)
        return details[0] if details else {}
    finally:
        admin.close()


def main() -> None:
    cfg = get_kafka_config()["kafka"]
    parser = argparse.ArgumentParser(description="Manage Kafka topics for Netflix stock streaming.")
    parser.add_argument("--bootstrap-servers", default=cfg["bootstrap_servers"])
    parser.add_argument("--topic", default=cfg["topic"])
    parser.add_argument("--partitions", type=int, default=cfg["num_partitions"])
    parser.add_argument("--replication-factor", type=int, default=cfg["replication_factor"])
    parser.add_argument("--list", action="store_true", help="List Kafka topics")
    parser.add_argument("--describe", action="store_true", help="Describe target topic")
    args = parser.parse_args()

    if args.list:
        list_topics(args.bootstrap_servers)
        return
    if args.describe:
        describe_topic(args.bootstrap_servers, args.topic)
        return

    ensure_topic(
        bootstrap_servers=args.bootstrap_servers,
        topic=args.topic,
        num_partitions=args.partitions,
        replication_factor=args.replication_factor,
    )


if __name__ == "__main__":
    main()
