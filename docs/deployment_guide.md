# Deployment & Operations Guide

## 1. Prerequisites

- Docker Desktop / Docker Engine with Docker Compose v2 (`docker compose`) or `docker-compose`.
- Internet access for initial Docker image builds and live Yahoo Finance (`yfinance`) market data (the producer automatically falls back to `data/raw/NFLX.csv` if Yahoo Finance is unreachable).

## 2. Configuration

1. Copy `.env.example` to `.env` if you want to customize environment defaults:
   - `PRODUCER_MODE`:
     - `auto` (default): Fetches recent 120d history from Yahoo Finance, streams warmup + recent bars, then switches to live polling.
     - `live`: Sends warmup window once, then polls live Yahoo Finance quotes continuously.
     - `replay`: Streams historical bars sequentially at `POLL_INTERVAL_SECONDS` (useful for offline demos).
   - `POLL_INTERVAL_SECONDS`: Seconds between emitted messages (default `5`).
2. Fine-grained YAML parameters live in `configs/spark_config.yaml`, `configs/kafka_config.yaml`, and `configs/model_config.yaml`.

## 3. Starting the Full Stack

From the project root:

```bash
docker compose up --build -d
```

Startup order handled automatically via healthchecks:
1. `zookeeper` -> healthy
2. `kafka` -> healthy (internal `kafka:9092`, host `localhost:29092`)
3. `kafka-init` -> creates topic `nflx-stock-stream` (3 partitions)
4. `producer` & `spark-streaming` -> ingest, feature-engineer, predict, detect alerts, write Parquet & JSON to `output/`
5. `dashboard` -> serves Streamlit UI at [http://localhost:8501](http://localhost:8501)

Optional Jupyter environment (for batch notebooks & exploratory analysis):
- `spark` service is available on [http://localhost:8888](http://localhost:8888).

## 4. Verifying Pipeline Health

```bash
docker compose ps
docker compose logs -f producer
docker compose logs -f spark-streaming
```

Expected outputs generated under `output/`:
- `output/streaming_predictions/parquet/` and `output/streaming_predictions/json/`
- `output/streaming_alerts/parquet/` and `output/streaming_alerts/json/`

## 5. Model Retraining & Maintenance

1. Run batch training scripts inside the `spark` container:
   - `python /app/src/preprocessing/clean_data.py`
   - `python /app/src/training/split_data.py`
   - `python /app/src/training/final_test_evaluation.py`
   - `python /app/src/training/verify_saved_model.py`
2. Restart `spark-streaming` so it reloads the updated `models/best_model` and `models/model_metadata.json`:
   ```bash
   docker compose restart spark-streaming
   ```

## 6. Resetting Streaming State (Clean Demo Run)

To replay the stream from scratch:

```bash
docker compose down -v
rm -rf checkpoints/streaming_predictions/* data/streaming_cache/* output/streaming_predictions/* output/streaming_alerts/*
docker compose up -d
```

## 7. Troubleshooting

- **Dashboard shows "No streaming predictions detected yet"**: Wait ~15–25 seconds after startup for `kafka-init`, initial `warmup_days` bars, and the first Spark micro-batch trigger.
- **Windows PySpark Hadoop `NativeIO` error**: Always run Spark jobs inside Docker (`spark` / `spark-streaming` containers) unless `HADOOP_HOME` and `winutils.exe` are configured on Windows.
- **Yahoo Finance rate limits / weekend market closed**: Set `PRODUCER_MODE=replay` in `.env` and restart `producer` to simulate continuous real-time candles during demos.
