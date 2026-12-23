from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from config import DATE_COLUMN, VOLATILITY_WINDOWS


def add_volatility_features(df: DataFrame) -> DataFrame:
    """
    Calculate rolling volatility features.

    Features:
        - Rolling_Volatility_{n}

    Required columns:
        Date, Log_Return
    """
    w = Window.orderBy(DATE_COLUMN)

    for period in VOLATILITY_WINDOWS:

        window = w.rowsBetween(-(period - 1), 0)

        df = df.withColumn(
            f"Rolling_Volatility_{period}",
            F.when(
                F.count("Log_Return").over(window) == period,
                F.stddev_samp("Log_Return").over(window)
            )
        )

    return df