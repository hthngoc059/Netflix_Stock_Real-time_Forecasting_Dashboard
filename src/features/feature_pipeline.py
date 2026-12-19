from pyspark.sql import DataFrame

from .technical_indicators import add_technical_indicators
from .price_features import add_price_features
from .volatility_features import add_volatility_features
from .volume_features import add_volume_features
from .lag_features import add_lag_features


def build_features(df: DataFrame) -> DataFrame:
    """
    Apply all feature engineering steps.

    Processing order:
        1. Price Movement
        2. Technical Indicators
        3. Volatility
        4. Volume
        5. Lag Features
    """

    # 1. Price Movement
    df = add_price_features(df)

    # 2. Technical Indicators
    df = add_technical_indicators(df)

    # 3. Volatility
    df = add_volatility_features(df)

    # 4. Volume
    df = add_volume_features(df)

    # 5. Lag Features
    df = add_lag_features(df)

    return df