from pathlib import Path

# ==================================================
# 1. PROJECT PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Input datasets
RAW_DATA_PATH = RAW_DATA_DIR / "NFLX.csv"
CLEAN_DATA_PATH = PROCESSED_DATA_DIR / "cleaned_data.parquet"

# Output datasets
FEATURED_DATA_PATH = PROCESSED_DATA_DIR / "featured_data.parquet"


# ==================================================
# 2. DATASET CONFIGURATION
# ==================================================

TICKER = "NFLX"

DATE_COLUMN = "Date"

PRICE_COLUMNS = [
    "Open",
    "High",
    "Low",
    "Close"
]

VOLUME_COLUMN = "Volume"


# ==================================================
# 3. TECHNICAL INDICATORS
# ==================================================

# Simple Moving Average
SMA_WINDOWS = [5, 10, 20]

# Relative Strength Index
RSI_PERIOD = 14

# Stochastic Oscillator
STOCH_PERIOD = 14
STOCH_SMOOTHING = 3

# Bollinger Bands
BOLLINGER_PERIOD = 20
BOLLINGER_STD = 2


# ==================================================
# 4. PRICE FEATURES
# ==================================================

PRICE_FEATURES = [
    "Log_Return",
    "Intraday_Return",
    "Overnight_Gap"
]


# ==================================================
# 5. VOLATILITY FEATURES
# ==================================================

VOLATILITY_WINDOWS = [5, 21]


# ==================================================
# 6. VOLUME FEATURES
# ==================================================

VOLUME_ROLLING_WINDOW = 20


# ==================================================
# 7. LAG FEATURES
# ==================================================

RETURN_LAGS = [1, 2, 3, 5]

ABSOLUTE_RETURN_LAGS = [1, 2, 3, 5]


# ==================================================
# 8. OUTLIER DETECTION
# ==================================================

ZSCORE_THRESHOLD = 4


# ==================================================
# 9. PREDICTION CONFIGURATION
# ==================================================

FORECAST_HORIZONS = {
    "next_day": 1,
    "five_day": 5
}