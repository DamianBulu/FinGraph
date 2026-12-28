# src/data_pipeline/process_local_news.py
#
# Reads the local FNSPID CSV (nasdaq_exteral_data.csv) in chunks, filters for the
# 15 monitored tickers (2018-2023), aligns timestamps to valid trading days from
# data/prices.parquet (post-16:00 ET / weekend -> next trading day), runs GPU-accelerated
# TitleDeduplicator (threshold=0.80) and FinBERTSentiment, and saves:
#   - data/news_scored.parquet     (article-level)
#   - data/daily_sentiment.parquet (aggregated per date, ticker)
#
# Run with: python -m src.data_pipeline.process_local_news

from pathlib import Path
import pandas as pd

from src.config import DATA_DIR, TICKERS
from src.data_pipeline.fetch_news import align_to_trading_day, load_trading_calendar
from src.nlp.deduplicator import TitleDeduplicator
from src.nlp.sentiment import FinBERTSentiment

# Ajustează calea dacă ai salvat CSV-ul în altă parte
LOCAL_CSV_PATH = DATA_DIR / "nasdaq_exteral_data.csv"

START_YEAR = "2018"
END_YEAR = "2023"
CHUNK_SIZE = 200_000
SIMILARITY_THRESHOLD = 0.80


def load_and_filter_csv(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Nu am găsit fișierul {csv_path}. "
            "Actualizează LOCAL_CSV_PATH sau mută nasdaq_exteral_data.csv în folderul data/."
        )

    ticker_set = set(TICKERS)
    usecols = ["Date", "Article_title", "Stock_symbol", "Url", "Publisher"]
    filtered_chunks = []
    total_scanned = 0

    print(f"Reading '{csv_path}' in chunks of {CHUNK_SIZE:,} rows...")

    for chunk in pd.read_csv(
        csv_path,
        usecols=usecols,
        chunksize=CHUNK_SIZE,
        dtype=str,
        on_bad_lines="skip",
        low_memory=True,
    ):
        total_scanned += len(chunk)

        # 1. Filtrează tickerele și titlurile valide
        mask_ticker = chunk["Stock_symbol"].isin(ticker_set)
        mask_title = chunk["Article_title"].notna() & (chunk["Article_title"].str.strip() != "")
        sub = chunk.loc[mask_ticker & mask_title]

        if not sub.empty:
            # 2. Filtru rapid pe an (2018-2023)
            years = sub["Date"].fillna("").str[:4]
            sub = sub.loc[(years >= START_YEAR) & (years <= END_YEAR)]
            if not sub.empty:
                filtered_chunks.append(sub)

        if total_scanned % 1_000_000 == 0:
            kept = sum(len(c) for c in filtered_chunks)
            print(f"  Scanned {total_scanned:,} rows | Kept {kept:,} matching rows...")

    if not filtered_chunks:
        return pd.DataFrame()

    df = pd.concat(filtered_chunks, ignore_index=True)
    df = df.rename(
        columns={
            "Date": "raw_date",
            "Stock_symbol": "ticker",
            "Article_title": "title",
            "Url": "url",
            "Publisher": "publisher",
        }
    )
    df["title"] = df["title"].str.strip()
    df["url"] = df["url"].fillna("")
    df["publisher"] = df["publisher"].fillna("")

    print(f"Finished reading {total_scanned:,} rows. Filtered rows ({START_YEAR}-{END_YEAR}): {len(df):,}")
    return df


def main():
    trading_days = load_trading_calendar()
    min_date, max_date = trading_days.min(), trading_days.max()

    df = load_and_filter_csv(LOCAL_CSV_PATH)
    if df.empty:
        print("[WARNING] No matching articles found.")
        return

    # 1. Conversie UTC -> ET și aliniere la ziua de tranzacționare (fără lookahead bias)
    ts_utc = pd.to_datetime(df["raw_date"], utc=True, errors="coerce")
    valid_mask = ts_utc.notna()
    df = df.loc[valid_mask].copy()
    ts_utc = ts_utc.loc[valid_mask]

    df["timestamp_et"] = ts_utc.dt.tz_convert("America/New_York")
    df["date"] = align_to_trading_day(df["timestamp_et"], trading_days)
    df = df.dropna(subset=["date"]).copy()
    df = df[(df["date"] >= min_date) & (df["date"] <= max_date)].copy()

    # 2. Eliminare duplicate exacte (date, ticker, title)
    before_exact = len(df)
    df = df.drop_duplicates(subset=["date", "ticker", "title"]).reset_index(drop=True)
    print(f"Removed {before_exact - len(df):,} exact duplicates. Remaining: {len(df):,}")

    # 3. Deduplicare semantică pe GPU
    deduper = TitleDeduplicator()
    df = deduper.deduplicate_df(df, similarity_threshold=SIMILARITY_THRESHOLD, batch_size=256)
    print(f"After semantic deduplication (threshold={SIMILARITY_THRESHOLD}): {len(df):,} articles")

    # 4. Scoring FinBERT pe GPU
    scorer = FinBERTSentiment()
    scored_df = scorer.score_df(df, batch_size=64)

    # Salvează fișierul la nivel de articol
    scored_df["timestamp_et_str"] = scored_df["timestamp_et"].dt.strftime("%Y-%m-%d %H:%M:%S %Z")
    out_cols = [
        "date",
        "timestamp_et_str",
        "ticker",
        "title",
        "publisher",
        "url",
        "sent_pos",
        "sent_neg",
        "sent_neu",
        "sent_score",
        "sent_label",
    ]
    scored_df = scored_df[out_cols].sort_values(["date", "ticker"]).reset_index(drop=True)

    news_out = DATA_DIR / "news_scored.parquet"
    scored_df.to_parquet(news_out, index=False)
    print(f"Saved article-level dataset: {news_out} | Shape: {scored_df.shape}")

    # 5. Agregare zilnică per (date, ticker)
    daily_df = (
        scored_df.groupby(["date", "ticker"], as_index=False)
        .agg(
            news_count=("sent_score", "count"),
            sent_mean=("sent_score", "mean"),
            sent_pos_mean=("sent_pos", "mean"),
            sent_neg_mean=("sent_neg", "mean"),
        )
        .sort_values(["date", "ticker"])
        .reset_index(drop=True)
    )

    daily_out = DATA_DIR / "daily_sentiment.parquet"
    daily_df.to_parquet(daily_out, index=False)
    print(f"Saved daily sentiment dataset: {daily_out} | Shape: {daily_df.shape}")

    # 6. Afișare samples pentru inspecție rapidă
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_colwidth", 70)

    print("\n--- Sample: news_scored.parquet (5 articole) ---")
    print(
        scored_df[["date", "timestamp_et_str", "ticker", "sent_label", "sent_score", "title"]]
        .head(5)
        .to_string(index=False)
    )

    print("\n--- Sample: daily_sentiment.parquet (5 zile/tickere) ---")
    print(daily_df.head(5).to_string(index=False))

    print("\n--- Distribuție articole per ticker ---")
    print(scored_df["ticker"].value_counts().to_string())


if __name__ == "__main__":
    main()
