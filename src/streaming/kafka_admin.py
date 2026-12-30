import time
from kafka.admin import KafkaAdminClient, NewTopic
from kafka.errors import KafkaError, TopicAlreadyExistsError

from src.utils.config_loader import load_kafka_config
from src.utils.logger import get_logger

logger = get_logger("kafka_admin")


def ensure_topic(
    bootstrap_servers: str,
    topic: str,
    num_partitions: int = 3,
    replication_factor: int = 1,
    max_retries: int = 20,
    retry_delay: float = 3.0,
) -> None:
    """Create the Kafka topic if missing, retrying until the broker is ready."""
    for attempt in range(1, max_retries + 1):
        admin = None
        try:
            admin = KafkaAdminClient(
                bootstrap_servers=bootstrap_servers,
                client_id="nflx-kafka-admin",
                request_timeout_ms=10000,
            )
            existing_topics = admin.list_topics()
            if topic in existing_topics:
                logger.info("Kafka topic '%s' already exists.", topic)
                return

            new_topic = NewTopic(
                name=topic,
                num_partitions=num_partitions,
                replication_factor=replication_factor,
            )
            admin.create_topics(new_topics=[new_topic], validate_only=False)
            logger.info(
                "Created Kafka topic '%s' (partitions=%d, replication=%d).",
                topic,
                num_partitions,
                replication_factor,
            )
            return
        except TopicAlreadyExistsError:
            logger.info("Kafka topic '%s' already exists.", topic)
            return
        except KafkaError as exc:
            logger.warning(
                "Kafka broker unavailable at %s (attempt %d/%d): %s. Retrying in %.1fs...",
                bootstrap_servers,
                attempt,
                max_retries,
                exc,
                retry_delay,
            )
            time.sleep(retry_delay)
        except Exception as exc:
            logger.warning(
                "Topic setup attempt %d/%d failed: %s",
                attempt,
                max_retries,
                exc,
            )
            time.sleep(retry_delay)
        finally:
            if admin is not None:
                try:
                    admin.close()
                except Exception:
                    pass

    raise RuntimeError(f"Unable to connect to Kafka broker at {bootstrap_servers} after {max_retries} attempts.")


if __name__ == "__main__":
    cfg = load_kafka_config()
    ensure_topic(
        bootstrap_servers=cfg["bootstrap_servers"],
        topic=cfg["topic"],
        num_partitions=cfg["num_partitions"],
        replication_factor=cfg["replication_factor"],
    )
