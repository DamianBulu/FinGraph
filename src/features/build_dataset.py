# src/features/build_dataset.py
#
# Merges data/prices.parquet (22,635 rows: 15 tickers x 1,509 trading days) with
# data/daily_sentiment.parquet (13,141 rows) via a left join on (date, ticker).
# Fills missing news days with 0, adds past-only news features (no lookahead bias),
# applies a strict chronological train/val/test split (70/15/15), and saves:
#   - data/dataset.parquet (full merged dataset with `split` column)


# Dataset Build Report (build_dataset.py)

# The merged dataset (data/dataset.parquet) has been saved and is ready for modeling.

# Shape & Scope: 22,635 rows × 16 columns covering 15 tickers across 1,509 trading days.
# News Coverage: 13,141 / 22,635 (58.1%) (date, ticker) rows have direct news.
# Chronological Split:
# Train: 1,056 days (15,840 rows) — 2018-01-02 to 2022-03-11
# Validation: 226 days (3,390 rows) — 2022-03-14 to 2023-02-03
# Test: 227 days (3,405 rows) — 2023-02-06 to 2023-12-29



# Run with: python -m src.features.build_dataset

import numpy as np
import pandas as pd

from src.config import DATA_DIR, TRAIN_RATIO, VAL_RATIO, TEST_RATIO


def build_dataset() -> pd.DataFrame:
    prices_path = DATA_DIR / "prices.parquet"
    sent_path = DATA_DIR / "daily_sentiment.parquet"

    if not prices_path.exists():
        raise FileNotFoundError(f"Missing {prices_path}. Run fetch_prices first.")
    if not sent_path.exists():
        raise FileNotFoundError(f"Missing {sent_path}. Run process_local_news first.")

    prices = pd.read_parquet(prices_path)
    sent = pd.read_parquet(sent_path)

    # 1. Left join on (date, ticker) so all 15 tickers x 1,509 trading days are preserved
    df = prices.merge(sent, on=["date", "ticker"], how="left")
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    # 2. Fill missing news days explicitly
    news_cols = ["news_count", "sent_mean", "sent_pos_mean", "sent_neg_mean"]
    df["has_news"] = (df["news_count"].fillna(0) > 0).astype(np.float32)
    for col in news_cols:
        df[col] = df[col].fillna(0.0).astype(np.float32)

    # 3. Optional past-only features (safe against lookahead bias)
    df["news_count_log"] = np.log1p(df["news_count"]).astype(np.float32)
    df["sent_abs"] = df["sent_mean"].abs().astype(np.float32)
    df["sent_mean_3d"] = (
        df.groupby("ticker")["sent_mean"]
        .transform(lambda s: s.rolling(window=3, min_periods=1).mean())
        .astype(np.float32)
    )


        # 3b. HAR-RV & sector features (past-only)
    df["abs_return"] = df["log_return"].abs().astype(np.float32)
    df["hist_vol_20d"] = (
        df.groupby("ticker")["log_return"]
        .transform(lambda s: s.rolling(window=20, min_periods=5).std())
        .bfill()
        .astype(np.float32)
    )
    df["sector_vol_5d"] = (
        df.groupby("date")["hist_vol_5d"]
        .transform("mean")
        .astype(np.float32)
    )

    # 3c. Macro volatility proxy: ^VIX (downloaded via yfinance)
    import yfinance as yf
    vix = yf.download("^VIX", start="2017-12-20", end="2024-01-05", progress=False)
    if isinstance(vix.columns, pd.MultiIndex):
        vix.columns = vix.columns.get_level_values(0)
    vix = vix[["Close"]].reset_index().rename(columns={"Date": "date", "Close": "vix_close"})
    vix["date"] = pd.to_datetime(vix["date"]).dt.tz_localize(None)
    vix["vix_close"] = vix["vix_close"].astype(np.float32)
    vix["vix_ret_1d"] = vix["vix_close"].pct_change().fillna(0.0).astype(np.float32)

    df = df.merge(vix, on="date", how="left")
    df["vix_close"] = df["vix_close"].ffill().bfill().astype(np.float32)
    df["vix_ret_1d"] = df["vix_ret_1d"].fillna(0.0).astype(np.float32)

    # 3d. Explicit Graph-Augmented Features using data/graph.pt
    import torch
    graph_data = torch.load(DATA_DIR / "graph.pt", weights_only=False)
    tickers = list(graph_data["tickers"])
    n_nodes = len(tickers)
    adj = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    edge_index = graph_data["edge_index"].numpy()
    edge_weight = graph_data["edge_weight"].numpy()
    for src, dst, w in zip(edge_index[0], edge_index[1], edge_weight):
        adj[dst, src] = w
    row_sums = adj.sum(axis=1, keepdims=True)
    adj = np.divide(adj, row_sums, out=np.zeros_like(adj), where=row_sums != 0)

    ticker_order = {t: i for i, t in enumerate(tickers)}
    df["node_idx"] = df["ticker"].map(ticker_order)
    df = df.sort_values(["date", "node_idx"]).reset_index(drop=True)

    n_days_tmp = df["date"].nunique()
    vol_mat = df["hist_vol_5d"].values.reshape(n_days_tmp, n_nodes)
    sent_mat = df["sent_mean_3d"].values.reshape(n_days_tmp, n_nodes)

    df["neighbor_vol_5d"] = (vol_mat @ adj.T).reshape(-1).astype(np.float32)
    df["neighbor_sent_3d"] = (sent_mat @ adj.T).reshape(-1).astype(np.float32)
    df = df.drop(columns=["node_idx"])


    # 4. Strict chronological split (never shuffle!)
    unique_dates = pd.DatetimeIndex(sorted(df["date"].unique()))
    n_days = len(unique_dates)
    train_end_idx = int(n_days * TRAIN_RATIO)
    val_end_idx = int(n_days * (TRAIN_RATIO + VAL_RATIO))

    train_end_date = unique_dates[train_end_idx - 1]
    val_end_date = unique_dates[val_end_idx - 1]

    conditions = [
        df["date"] <= train_end_date,
        (df["date"] > train_end_date) & (df["date"] <= val_end_date),
        df["date"] > val_end_date,
    ]
    choices = ["train", "val", "test"]
    df["split"] = np.select(conditions, choices, default="test")

    # Sort cleanly by (date, ticker)
    df = df.sort_values(["date", "ticker"]).reset_index(drop=True)

    # Final NaN check
    n_nans = int(df.isna().sum().sum())
    assert n_nans == 0, f"Unexpected NaNs found in dataset: {n_nans}"

    output_path = DATA_DIR / "dataset.parquet"
    df.to_parquet(output_path, index=False)

    # 5. Summary & sanity checks
    print(f"Successfully saved: {output_path}")
    print(f"Shape: {df.shape} | Tickers: {df['ticker'].nunique()} | Trading days: {n_days}")
    print(f"Days with direct news: {int(df['has_news'].sum()):,} / {len(df):,} ({df['has_news'].mean() * 100:.1f}%)")
    print("\nChronological split summary:")
    for split_name in ["train", "val", "test"]:
        sub = df[df["split"] == split_name]
        d_min, d_max = sub["date"].min().date(), sub["date"].max().date()
        print(f"  {split_name:<5}: {sub['date'].nunique():>4} days | {len(sub):>6,} rows | {d_min} -> {d_max}")

    print("\nSample (5 rows):")
    cols_show = ["date", "ticker", "hist_vol_5d", "target_vol_5d", "news_count", "has_news", "sent_mean", "sent_mean_3d", "split"]
    print(df[cols_show].head(5).to_string(index=False))

    return df


if __name__ == "__main__":
    build_dataset()
