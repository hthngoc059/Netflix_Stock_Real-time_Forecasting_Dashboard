from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from config import DATE_COLUMN, VOLUME_COLUMN, VOLUME_ROLLING_WINDOW


def add_volume_features(df: DataFrame) -> DataFrame:
    """
    Calculate trading volume features.

    Features:
        - Log_Volume
        - Volume_Ratio_{VOLUME_ROLLING_WINDOW}

    Required columns:
        Date, Volume
    """
    # 1. Log Volume
    df = df.withColumn(
        "Log_Volume",
        F.when(
            F.col(VOLUME_COLUMN) >= 0,
            F.log1p(F.col(VOLUME_COLUMN))
        )
    )

    # 2. Volume Ratio
    w = (
        Window.orderBy(DATE_COLUMN)
        .rowsBetween(-(VOLUME_ROLLING_WINDOW - 1), 0)
    )

    df = df.withColumn(
        "_Avg_Volume",
        F.avg(VOLUME_COLUMN).over(w)
    )

    df = df.withColumn(
        f"Volume_Ratio_{VOLUME_ROLLING_WINDOW}",
        F.when(
            (F.count(VOLUME_COLUMN).over(w) == VOLUME_ROLLING_WINDOW) &
            (F.col("_Avg_Volume") != 0),
            F.col(VOLUME_COLUMN) / F.col("_Avg_Volume")
        )
    )

    return df.drop("_Avg_Volume")