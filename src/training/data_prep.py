import math
from typing import Dict, List, Tuple

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import SQLTransformer, StandardScaler, VectorAssembler
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from config import CLEAN_DATA_PATH, DATE_COLUMN, FEATURED_DATA_PATH
from src.features.feature_pipeline import build_features
from src.utils.config_loader import get_model_config
from src.utils.logger import get_logger

logger = get_logger(__name__)

BOLLINGER_SQL = (
    "SELECT *, "
    "CASE WHEN (Bollinger_Upper - Bollinger_Lower) > 0 "
    "THEN (Close - Bollinger_Lower) / (Bollinger_Upper - Bollinger_Lower) "
    "ELSE 0.5 END AS Bollinger_Position, "
    "CASE WHEN Bollinger_Middle > 0 "
    "THEN (Bollinger_Upper - Bollinger_Lower) / Bollinger_Middle "
    "ELSE 0.0 END AS Bollinger_Width "
    "FROM __THIS__"
)

BASE_REQUIRED_COLS = [
    "Log_Return",
    "Intraday_Return",
    "Overnight_Gap",
    "Absolute_Return",
    "Close_SMA_Ratio_5",
    "Close_SMA_Ratio_10",
    "Close_SMA_Ratio_20",
    "RSI_14",
    "STOCH_K_14",
    "STOCH_D_3",
    "Bollinger_Middle",
    "Bollinger_Upper",
    "Bollinger_Lower",
    "Rolling_Volatility_5",
    "Rolling_Volatility_21",
    "Log_Volume",
    "Volume_Ratio_20",
    "Return_Lag_1",
    "Return_Lag_2",
    "Return_Lag_3",
    "Return_Lag_5",
    "Absolute_Return_Lag_1",
    "Absolute_Return_Lag_2",
    "Absolute_Return_Lag_3",
    "Absolute_Return_Lag_5",
]


def get_feature_columns() -> List[str]:
    cfg = get_model_config()
    return list(cfg.get("features", []))


def load_modeling_dataset(
    spark: SparkSession,
    featured_path: str = str(FEATURED_DATA_PATH),
    clean_path: str = str(CLEAN_DATA_PATH),
    horizon: int = 1,
) -> DataFrame:
    feat_file = spark.read.parquet(featured_path) if _path_exists(featured_path) else None
    if feat_file is None:
        logger.info("Featured dataset not found; building features from %s", clean_path)
        cleaned_df = spark.read.parquet(clean_path).orderBy(DATE_COLUMN)
        df = build_features(cleaned_df)
    else:
        df = feat_file.orderBy(DATE_COLUMN)

    w = Window.orderBy(DATE_COLUMN)
    df = df.withColumn("Target_Next_Close", F.lead("Close", horizon).over(w))
    df = df.withColumn(
        "Target_Log_Return",
        F.when(
            (F.col("Close") > 0) & (F.col("Target_Next_Close") > 0),
            F.log(F.col("Target_Next_Close") / F.col("Close")),
        ),
    )
    df = df.withColumn("Target_Abs_Return", F.abs(F.col("Target_Log_Return")))

    required = BASE_REQUIRED_COLS + ["Close", "Target_Next_Close", "Target_Log_Return"]
    clean_df = df.dropna(subset=required).orderBy(DATE_COLUMN)
    return clean_df


def _path_exists(path_str: str) -> bool:
    from pathlib import Path
    return Path(path_str).exists()


def temporal_split(
    df: DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> Tuple[DataFrame, DataFrame, DataFrame]:
    """Chronological train/val/test split without random shuffling."""
    w = Window.orderBy(DATE_COLUMN)
    indexed = df.withColumn("_row_idx", F.row_number().over(w) - 1)
    total = indexed.count()
    if total < 30:
        raise ValueError(f"Insufficient rows for temporal split: {total}")

    train_end = max(1, int(math.floor(total * train_ratio)))
    val_end = max(train_end + 1, int(math.floor(total * (train_ratio + val_ratio))))
    if val_end >= total:
        val_end = total - 1

    train_df = indexed.filter(F.col("_row_idx") < train_end).drop("_row_idx").cache()
    val_df = indexed.filter((F.col("_row_idx") >= train_end) & (F.col("_row_idx") < val_end)).drop("_row_idx").cache()
    test_df = indexed.filter(F.col("_row_idx") >= val_end).drop("_row_idx").cache()

    logger.info(
        "Temporal split counts -> train: %d, val: %d, test: %d (total: %d)",
        train_df.count(),
        val_df.count(),
        test_df.count(),
        total,
    )
    return train_df, val_df, test_df


def build_preprocessing_stages(feature_cols: List[str]) -> List:
    bollinger_transformer = SQLTransformer(statement=BOLLINGER_SQL)
    assembler = VectorAssembler(
        inputCols=feature_cols,
        outputCol="raw_features",
        handleInvalid="skip",
    )
    scaler = StandardScaler(
        inputCol="raw_features",
        outputCol="scaled_features",
        withMean=True,
        withStd=True,
    )
    return [bollinger_transformer, assembler, scaler]


def fit_preprocessing_pipeline(train_df: DataFrame, feature_cols: List[str]) -> PipelineModel:
    stages = build_preprocessing_stages(feature_cols)
    return Pipeline(stages=stages).fit(train_df)
