# Documentation for fetch_news.py
# src/data_pipeline/fetch_news.py streams the FNSPID financial news dataset from Hugging Face,
# filters articles efficiently for the 15 monitored tickers strictly within the 2018-2023 window,
# converts UTC timestamps to US Eastern Time (America/New_York), and aligns each article to a valid
# trading day from data/prices.parquet.
#
# To prevent lookahead bias:
# - News published at or after 16:00 ET (market close) is assigned to the next trading day.
# - Weekend or holiday news is assigned to the next available trading day.
# - Only news within the trading date range present in data/prices.parquet is kept.
#
# Output is saved once at the end to data/news.parquet.

from dotenv import load_dotenv
load_dotenv()

import pandas as pd
from datasets import load_dataset

from src.config import DATA_DIR, TICKERS

MARKET_CLOSE_HOUR_ET = 16
DATASET_NAME = "Zihan1004/FNSPID"
START_YEAR = "2018"
END_YEAR = "2023"
LOG_EVERY_SCANNED = 500_000


def load_trading_calendar() -> pd.DatetimeIndex:
    prices_path = DATA_DIR / "prices.parquet"
    if not prices_path.exists():
        raise FileNotFoundError(
            f"Missing {prices_path}. Run `python -m src.data_pipeline.fetch_prices` first."
        )
    prices = pd.read_parquet(prices_path, columns=["date"])
    trading_days = pd.DatetimeIndex(sorted(prices["date"].unique()))
    return trading_days


def align_to_trading_day(timestamps_et: pd.Series, trading_days: pd.DatetimeIndex) -> pd.Series:
    """
    Aligns each ET timestamp to the first trading day where the news can legally affect Close price:
    - If published before 16:00 ET on a trading day -> same day.
    - If published at/after 16:00 ET -> next calendar day, then forward to next trading day.
    - If published on a weekend/holiday -> next trading day.
    """
    # Shift date forward by 1 day if published at or after 16:00 ET
    effective_dates = timestamps_et.dt.normalize()
    after_close_mask = timestamps_et.dt.hour >= MARKET_CLOSE_HOUR_ET
    effective_dates = effective_dates + pd.to_timedelta(after_close_mask.astype(int), unit="D")

    # Remove timezone info for alignment with DatetimeIndex from prices.parquet
    effective_dates_naive = effective_dates.dt.tz_localize(None)

    # Use searchsorted (side="left") to find the first trading day >= effective_date
    idx = trading_days.searchsorted(effective_dates_naive, side="left")

    max_idx = len(trading_days)
    aligned = [trading_days[i] if i < max_idx else pd.NaT for i in idx]
    return pd.Series(aligned, index=timestamps_et.index)


def fetch_and_filter_news(max_rows_to_scan: int | None = None) -> pd.DataFrame:
    trading_days = load_trading_calendar()
    min_date = trading_days.min()
    max_date = trading_days.max()
    ticker_set = set(TICKERS)

    print(f"Trading calendar loaded: {min_date.date()} -> {max_date.date()} ({len(trading_days)} days)")
    print(f"Streaming '{DATASET_NAME}' for {len(TICKERS)} tickers ({START_YEAR}-{END_YEAR})...")

    ds = load_dataset(DATASET_NAME, split="train", streaming=True)

    rows = []
    scanned = 0
    kept = 0

    for row in ds:
        scanned += 1
        if max_rows_to_scan is not None and scanned > max_rows_to_scan:
            break

        if scanned % LOG_EVERY_SCANNED == 0:
            print(f"Scanned {scanned:,} rows | Kept {kept:,} matching articles ({START_YEAR}-{END_YEAR})...")

        # 1. Fast ticker filter
        symbol = row.get("Stock_symbol")
        if symbol not in ticker_set:
            continue

        # 2. Fast year filter (skips out-of-range articles before storing in memory)
        date_str = row.get("Date")
        if not date_str:
            continue
        year_str = str(date_str)[:4]
        if year_str < START_YEAR or year_str > END_YEAR:
            continue

        # 3. Title check
        title = row.get("Article_title")
        if not title:
            continue

        rows.append(
            {
                "raw_date": date_str,
                "ticker": symbol,
                "title": str(title).strip(),
                "url": row.get("Url") or "",
                "publisher": row.get("Publisher") or "",
            }
        )
        kept += 1

    print(f"Finished scanning {scanned:,} rows. Raw matching articles ({START_YEAR}-{END_YEAR}): {kept:,}")

    if not rows:
        print("[WARNING] No matching articles found.")
        return pd.DataFrame()

    df = pd.DataFrame(rows)

    # Parse UTC timestamps and convert to US Eastern Time (America/New_York)
    ts_utc = pd.to_datetime(df["raw_date"], utc=True, errors="coerce")
    valid_mask = ts_utc.notna()
    df = df.loc[valid_mask].copy()
    ts_utc = ts_utc.loc[valid_mask]

    df["timestamp_et"] = ts_utc.dt.tz_convert("America/New_York")
    df["date"] = align_to_trading_day(df["timestamp_et"], trading_days)

    # Keep only rows that align cleanly within our trading calendar range
    df = df.dropna(subset=["date"]).copy()
    df = df[(df["date"] >= min_date) & (df["date"] <= max_date)].copy()

    # Drop exact duplicates (same ticker, date, title)
    before_dedupe = len(df)
    df = df.drop_duplicates(subset=["date", "ticker", "title"]).reset_index(drop=True)

    # Keep clean columns (drop tz-aware column or save as ISO string if needed)
    df["timestamp_et_str"] = df["timestamp_et"].dt.strftime("%Y-%m-%d %H:%M:%S %Z")
    out_cols = ["date", "timestamp_et_str", "ticker", "title", "publisher", "url"]
    df = df[out_cols].sort_values(["date", "ticker"]).reset_index(drop=True)

    output_path = DATA_DIR / "news.parquet"
    df.to_parquet(output_path, index=False)

    print(f"Removed {before_dedupe - len(df):,} exact duplicate titles.")
    print(f"Successfully saved: {output_path}")
    print(f"Shape: {df.shape} | Date range: {df['date'].min().date()} -> {df['date'].max().date()}")
    print("Articles per ticker:")
    print(df["ticker"].value_counts().to_string())
    return df


if __name__ == "__main__":
    # Set max_rows_to_scan=50000 for a quick test first if desired, or None for full stream
    fetch_and_filter_news(max_rows_to_scan=None)


# Run with: python -m src.data_pipeline.fetch_news
