# Documentation for config.py
# src/config.py centralizes all core project paths, the 15 monitored tech tickers,
# market data parameters, and the strict chronological train/validation/test split ratios.
# Importing these constants across modules ensures consistency and avoids hardcoded values.

from pathlib import Path

# Project paths
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"

DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

# The 15 monitored companies (all with full 2018-2023 price history and FNSPID news coverage)
TICKERS = [
    # Big Tech / Cloud / Software
    "NVDA", "MSFT", "AAPL", "GOOGL", "AMZN", "CRM", "TSLA",
    # Semiconductors
    "TSM", "ASML", "AVGO", "AMD", "MU", "INTC", "QCOM",
    # Infrastructure
    "EQIX",
]

# Market data parameters
PRICE_YEARS = 6
LOOKBACK_DAYS = 10      # Input window for the GNN
FORECAST_HORIZON = 5    # Target: realized volatility over the next 5 days

# Strict chronological split (never shuffle!)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
