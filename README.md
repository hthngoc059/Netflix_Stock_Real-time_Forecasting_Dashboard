# Netflix Stock Real-Time Forecasting Dashboard

Scalable and distributed computing project implementing an end-to-end batch training and real-time streaming stock forecasting pipeline for Netflix (`NFLX`) with **Apache Spark**, **Apache Kafka**, **Spark MLlib**, and **Streamlit**.

## Team Division

| Member | Scope | Key Modules |
|---|---|---|
| **Member 1** | Data Preprocessing & Feature Engineering | `config.py`, `src/preprocessing/clean_data.py`, `src/features/*`, `notebooks/eda.ipynb` |
| **Member 2** | Model Development, Tuning, Ensemble & Backtesting | `src/training/*`, `models/best_model/`, `models/MODEL_HANDOVER.md`, `output/*` |
| **Member 3** | Kafka Setup & Yahoo Finance Real-Time Producer | `src/streaming/kafka_admin.py`, `src/streaming/producer.py`, `configs/kafka_config.yaml` |
| **Member 4** | Spark Structured Streaming & Alert System | `src/streaming/spark_streaming.py`, `src/streaming/alert_system.py`, `configs/spark_config.yaml` |
| **Member 5** | Streamlit Dashboard, Docker Compose & Docs | `src/dashboard/*`, `docker/*`, `docker-compose.yml`, `docs/*` |

## Project Structure

```text
Netflix_Stock_Real-time_Forecasting_Dashboard/
├── configs/                        # Spark, Kafka, and model/alert YAML configs
├── data/
│   ├── raw/NFLX.csv                # Historical Kaggle dataset (2018-02-05 to 2022-02-04)
│   ├── processed/                  # Cleaned, featured, model-ready, and split Parquets
│   └── streaming_cache/            # Bounded 90-day rolling cache for streaming windows
├── docker/                         # Dockerfiles for producer, spark-streaming, dashboard
├── docs/                           # Architecture and deployment documentation
├── models/
│   ├── best_model/                 # Saved Spark ML PipelineModel (Tuned Linear Regression)
│   ├── model_metadata.json         # Feature contract (34 features) & hyperparameters
│   └── MODEL_HANDOVER.md           # Integration spec from Member 2
├── notebooks/eda.ipynb             # Exploratory data analysis
├── output/                         # Evaluation metrics, backtests & streaming Parquet/JSON outputs
├── spark/Dockerfile                # Jupyter + PySpark development container
├── src/
│   ├── preprocessing/              # Raw data cleaning
│   ├── features/                   # Shared feature_pipeline.py used by batch & streaming
│   ├── training/                   # Split, correlation, baseline, tuning, ensemble, backtest
│   ├── streaming/                  # Kafka admin, Yahoo Finance producer, Spark streaming, alerts
│   ├── dashboard/                  # Streamlit app, data loader & Plotly UI components
│   └── utils/                      # Config loader, SparkSession builder & logging
├── tests/                          # Automated unit tests
├── config.py                       # Core feature & dataset constants
├── docker-compose.yml              # Full stack (Zookeeper, Kafka, Producer, Spark, Streamlit)
└── requirements.txt
```

## Quick Start (Docker Compose)

```bash
docker compose up --build -d
```

- **Streamlit Dashboard**: [http://localhost:8501](http://localhost:8501)
- **JupyterLab (Spark)**: [http://localhost:8888](http://localhost:8888)
- **Kafka (Host Port)**: `localhost:29092` (`kafka:9092` inside Docker network)

## Running Tests Locally

```bash
pytest tests -v
```

## Documentation

- [System Architecture](docs/system_architecture.md)
- [Deployment & Operations Guide](docs/deployment_guide.md)
- [Model Handover Specification](models/MODEL_HANDOVER.md)
