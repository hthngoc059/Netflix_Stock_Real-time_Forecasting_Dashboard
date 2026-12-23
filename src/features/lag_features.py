from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from config import DATE_COLUMN


def add_lag_features(df: DataFrame) -> DataFrame:
    """
    Calculate historical lag features.

    Features:
        - Return_Lag_1, Return_Lag_2, Return_Lag_3, Return_Lag_5
        - Absolute_Return_Lag_1, Absolute_Return_Lag_2,
        Absolute_Return_Lag_3, Absolute_Return_Lag_5
    """

    w = Window.orderBy(DATE_COLUMN)

    for lag in [1, 2, 3, 5]:

        df = df.withColumn(
            f"Return_Lag_{lag}",
            F.lag("Log_Return", lag).over(w)
        )

        df = df.withColumn(
            f"Absolute_Return_Lag_{lag}",
            F.lag("Absolute_Return", lag).over(w)
        )

    return df