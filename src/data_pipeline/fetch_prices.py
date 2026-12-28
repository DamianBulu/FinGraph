# Documentation for fetch_prices.py
#
# Downloads historical daily adjusted closing prices for the 15 monitored tickers via
# yfinance for the fixed 2018-2023 window (aligned with the FNSPID news dataset), using
# small before/after buffers so rolling history and forward targets remain complete at
# the boundaries. Saves (and overwrites) the result to data/prices.parquet.
#
# Features & target per (date, ticker):
# - log_return: daily logarithmic return between day t-1 and day t.
# - hist_vol_5d / hist_vol_10d: past-only rolling std of log_return (5 and 10 trading days).
# - target_vol_5d: future realized volatility over [t+1 ... t+5] via .shift(-FORECAST_HORIZON)
#   to strictly prevent lookahead bias.
#
# With the updated 15 tickers from src/config.py (replacing META, CEG, PLTR with CRM, INTC, QCOM),
# all 15 companies have full 2018-2023 trading history (~1509 trading days each, ~22,635 rows total).
#
# Run with: python -m src.data_pipeline.fetch_prices

import numpy as np
import pandas as pd
import yfinance as yf
from datetime import timedelta

from src.config import DATA_DIR, TICKERS, FORECAST_HORIZON

START_DATE = "2018-01-01"
END_DATE = "2023-12-31"


def fetch_and_process_prices() -> pd.DataFrame:
    window_start = pd.Timestamp(START_DATE)
    window_end = pd.Timestamp(END_DATE)

    # Small buffers so rolling windows (start) and forward target (end) don't drop 2018-2023 rows
    dl_start = (window_start - timedelta(days=30)).strftime("%Y-%m-%d")
    dl_end = (window_end + timedelta(days=15)).strftime("%Y-%m-%d")

    print(
        f"Downloading prices for {len(TICKERS)} companies "
        f"(window: {START_DATE} -> {END_DATE}, with buffer: {dl_start} -> {dl_end})..."
    )

    raw = yf.download(
        tickers=TICKERS,
        start=dl_start,
        end=dl_end,
        auto_adjust=True,
        progress=True,
    )

    # Extract only adjusted closing prices (Close)
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    close = close.dropna(how="all")

    records = []
    for ticker in TICKERS:
        if ticker not in close.columns:
            print(f"[WARNING] Ticker {ticker} is missing from the downloaded data.")
            continue

        df = pd.DataFrame({"close": close[ticker]}).dropna()
        df["ticker"] = ticker
        df["date"] = pd.to_datetime(df.index).tz_localize(None).normalize()

        # 1. Daily log-return (uses only t and t-1 -> no leakage)
        df["log_return"] = np.log(df["close"] / df["close"].shift(1))

        # 2. Historical volatility (strictly uses past data up to day t inclusive)
        df["hist_vol_5d"] = df["log_return"].rolling(window=5).std()
        df["hist_vol_10d"] = df["log_return"].rolling(window=10).std()

        # 3. TARGET: Realized volatility over the next 5 days (t+1 ... t+5)
        df["target_vol_5d"] = (
            df["log_return"]
            .rolling(window=FORECAST_HORIZON)
            .std()
            .shift(-FORECAST_HORIZON)
        )

        # Restrict strictly to 2018-2023 AFTER computing rolling/shifted columns
        df = df[(df["date"] >= window_start) & (df["date"] <= window_end)]
        df = df.dropna(subset=["log_return", "hist_vol_10d", "target_vol_5d"]).copy()
        records.append(
            df[["date", "ticker", "close", "log_return", "hist_vol_5d", "hist_vol_10d", "target_vol_5d"]]
        )

    final_df = pd.concat(records, ignore_index=True)
    final_df = final_df.sort_values(["date", "ticker"]).reset_index(drop=True)

    output_path = DATA_DIR / "prices.parquet"
    final_df.to_parquet(output_path, index=False)  # Overwrites existing file

    print(f"Successfully saved: {output_path}")
    print(f"Shape: {final_df.shape} | Date range: {final_df['date'].min().date()} -> {final_df['date'].max().date()}")
    print(f"Companies present: {final_df['ticker'].nunique()}")
    print("\nTrading days per ticker:")
    print(final_df["ticker"].value_counts().sort_values().to_string())
    return final_df


if __name__ == "__main__":
    fetch_and_process_prices()
