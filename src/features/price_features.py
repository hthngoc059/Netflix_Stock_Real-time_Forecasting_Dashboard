from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from config import DATE_COLUMN


def add_price_features(df: DataFrame) -> DataFrame:
    """
    Calculate daily price movement features.

    Features:
        - Log_Return
        - Intraday_Return
        - Overnight_Gap
        - Absolute_Return

    Required columns:
        Date, Open, Close
    """
    w = Window.orderBy(DATE_COLUMN)

    # Previous closing price
    df = df.withColumn(
        "Prev_Close",
        F.lag("Close", 1).over(w)
    )

    # 1. Log Return
    df = df.withColumn(
        "Log_Return",
        F.when(
            (F.col("Close") > 0) & (F.col("Prev_Close") > 0),
            F.log(F.col("Close") / F.col("Prev_Close"))
        )
    )

    # 2. Intraday Return
    df = df.withColumn(
        "Intraday_Return",
        F.when(
            F.col("Open") != 0,
            (F.col("Close") - F.col("Open")) / F.col("Open")
        )
    )

    # 3. Overnight Gap
    df = df.withColumn(
        "Overnight_Gap",
        F.when(
            F.col("Prev_Close") != 0,
            (F.col("Open") - F.col("Prev_Close")) /
            F.col("Prev_Close")
        )
    )

    # 4. Absolute Return
    df = df.withColumn(
        "Absolute_Return",
        F.abs(F.col("Log_Return"))
    )

    return df