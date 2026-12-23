from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from config import (
    DATE_COLUMN,
    SMA_WINDOWS,
    RSI_PERIOD,
    STOCH_PERIOD,
    STOCH_SMOOTHING,
    BOLLINGER_PERIOD,
    BOLLINGER_STD
)


def add_technical_indicators(df: DataFrame) -> DataFrame:
    """
    Calculate trend and momentum indicators.

    Features:
        - SMA_{n}
        - Close_SMA_Ratio_{n}
        - RSI_{RSI_PERIOD}
        - STOCH_K_{STOCH_PERIOD}
        - STOCH_D_{STOCH_SMOOTHING}
        - Bollinger_Middle
        - Bollinger_Upper
        - Bollinger_Lower

    Required columns:
        Date, High, Low, Close
    """
    # Window ordered by date
    w = Window.orderBy(DATE_COLUMN)

    # Create rolling windows
    sma_windows = {
        period: w.rowsBetween(-(period - 1), 0)
        for period in SMA_WINDOWS
    }

    rsi_window = w.rowsBetween(-(RSI_PERIOD - 1), 0)
    stoch_window = w.rowsBetween(-(STOCH_PERIOD - 1), 0)
    stoch_smoothing_window = w.rowsBetween(
        -(STOCH_SMOOTHING - 1), 0
    )
    bollinger_window = w.rowsBetween(
        -(BOLLINGER_PERIOD - 1), 0
    )

    # 1. Simple Moving Average
    for period, window in sma_windows.items():
        df = df.withColumn(
            f"SMA_{period}",
            F.when(
                F.count("Close").over(window) == period,
                F.avg("Close").over(window)
            )
        )

    # 2. Close / SMA Ratios
    for period in SMA_WINDOWS:
        df = df.withColumn(
            f"Close_SMA_Ratio_{period}",
            F.when(
                F.col(f"SMA_{period}") != 0,
                F.col("Close") / F.col(f"SMA_{period}")
            )
        )

    # 3. Calculate price changes
    df = df.withColumn(
        "_Price_Change",
        F.col("Close") - F.lag("Close", 1).over(w)
    )

    df = (
        df
        .withColumn(
            "_Gain",
            F.when(
                F.col("_Price_Change") > 0,
                F.col("_Price_Change")
            )
        )
        .withColumn(
            "_Loss",
            F.when(
                F.col("_Price_Change") < 0,
                -F.col("_Price_Change")
            )
        )
    )

    # 4. RSI (Cutler's RSI)
    df = (
        df
        .withColumn(
            "_Avg_Gain",
            F.avg("_Gain").over(rsi_window)
        )
        .withColumn(
            "_Avg_Loss",
            F.avg("_Loss").over(rsi_window)
        )
        .withColumn(
            "_Gain_Count",
            F.count("_Price_Change").over(rsi_window)
        )
    )

    df = df.withColumn(
        f"RSI_{RSI_PERIOD}",
        F.when(F.col("_Gain_Count") < RSI_PERIOD, None)
        .when(
            (F.col("_Avg_Gain") == 0) &
            (F.col("_Avg_Loss") == 0),
            50.0
        )
        .when(F.col("_Avg_Loss") == 0, 100.0)
        .when(F.col("_Avg_Gain") == 0, 0.0)
        .otherwise(
            100 - (
                100 / (
                    1 + F.col("_Avg_Gain") /
                    F.col("_Avg_Loss")
                )
            )
        )
    )

    # 5. Stochastic Oscillator
    df = (
        df
        .withColumn(
            "_Highest_High",
            F.max("High").over(stoch_window)
        )
        .withColumn(
            "_Lowest_Low",
            F.min("Low").over(stoch_window)
        )
        .withColumn(
            "_High_Count",
            F.count("High").over(stoch_window)
        )
        .withColumn(
            "_Low_Count",
            F.count("Low").over(stoch_window)
        )
    )

    df = df.withColumn(
        f"STOCH_K_{STOCH_PERIOD}",
        F.when(
            (F.col("_High_Count") < STOCH_PERIOD) |
            (F.col("_Low_Count") < STOCH_PERIOD),
            None
        ).when(
            F.col("_Highest_High") == F.col("_Lowest_Low"),
            None
        ).otherwise(
            (
                (F.col("Close") - F.col("_Lowest_Low")) /
                (F.col("_Highest_High") - F.col("_Lowest_Low"))
            ) * 100
        )
    )

    # %D: Moving average of %K
    stoch_k_column = f"STOCH_K_{STOCH_PERIOD}"

    df = df.withColumn(
        f"STOCH_D_{STOCH_SMOOTHING}",
        F.when(
            F.count(stoch_k_column).over(stoch_smoothing_window)
            == STOCH_SMOOTHING,
            F.avg(stoch_k_column).over(stoch_smoothing_window)
        )
    )

    # 6. Bollinger Bands

    # Middle Band
    df = df.withColumn(
        "Bollinger_Middle",
        F.when(
            F.count("Close").over(bollinger_window)
            == BOLLINGER_PERIOD,
            F.avg("Close").over(bollinger_window)
        )
    )

    # Standard Deviation
    df = df.withColumn(
        "_STD",
        F.when(
            F.count("Close").over(bollinger_window)
            == BOLLINGER_PERIOD,
            F.stddev_samp("Close").over(bollinger_window)
        )
    )

    # Upper and Lower Bands
    df = (
        df
        .withColumn(
            "Bollinger_Upper",
            F.col("Bollinger_Middle") +
            BOLLINGER_STD * F.col("_STD")
        )
        .withColumn(
            "Bollinger_Lower",
            F.col("Bollinger_Middle") -
            BOLLINGER_STD * F.col("_STD")
        )
    )

    # Remove intermediate columns
    return df.drop(
        "_Price_Change",
        "_Gain",
        "_Loss",
        "_Avg_Gain",
        "_Avg_Loss",
        "_Gain_Count",
        "_Highest_High",
        "_Lowest_Low",
        "_High_Count",
        "_Low_Count",
        "_STD"
    )