# src/ml/dataset_gnn.py
#
# Builds PyTorch Dataset / DataLoader objects of spatio-temporal graph snapshots
# from data/dataset.parquet and data/graph.pt:
#   - X: [LOOKBACK_DAYS, num_nodes (15), num_features] (strictly past/current features)
#   - y: [num_nodes (15)] (target_vol_5d at the end of the lookback window, day t)
#
# StandardScaler is fit STRICTLY on the training split to prevent data leakage.
# Supports feature_mode="price_only" or "all" for ablation studies.

# Structure;

# Graph: 15 nodes | 74 edges
# Features: 10 | Samples -> train=1047 | val=226 | test=227
# Batch shapes -> X: (32, 10, 15, 10) [B, T, N, F] | y: (32, 15) [B, N]
# Quick sanity check: python -m src.ml.dataset_gnn

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from src.config import DATA_DIR

PRICE_FEATURES = [
    "log_return",
    "abs_return",
    "hist_vol_5d",
    "hist_vol_10d",
    "hist_vol_20d",
    "sector_vol_5d",
    "vix_close",
    "vix_ret_1d",
]

# Păstrăm doar semnalele de sentiment cele mai puțin zgomotoase
NEWS_FEATURES = [
    "news_count_log",
    "sent_mean_3d",
    "neighbor_sent_3d",
]

ALL_FEATURES = PRICE_FEATURES + NEWS_FEATURES

TARGET_COL = "target_vol_5d"


class TemporalGraphDataset(Dataset):
    """
    Each item represents a graph snapshot window ending on day t:
      - x: FloatTensor of shape [lookback, num_nodes, num_features]
      - y: FloatTensor of shape [num_nodes]
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, indices: list[int], lookback: int):
        self.X = torch.tensor(X, dtype=torch.float32)  # [T, N, F]
        self.y = torch.tensor(y, dtype=torch.float32)  # [T, N]
        self.indices = indices
        self.lookback = lookback

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        t = self.indices[idx]
        x_seq = self.X[t - self.lookback + 1 : t + 1]  # [lookback, N, F]
        y_target = self.y[t]  # [N]
        return x_seq, y_target


def load_graph_and_dataloaders(
    lookback: int = 10,
    batch_size: int = 32,
    feature_mode: str = "all",
):
    """
    Loads data/graph.pt and data/dataset.parquet, aligns node order, scales features
    strictly on the train split, and returns:
      graph_data, (train_loader, val_loader, test_loader), num_features, scaler
    """
    graph_path = DATA_DIR / "graph.pt"
    dataset_path = DATA_DIR / "dataset.parquet"

    if not graph_path.exists():
        raise FileNotFoundError(f"Missing {graph_path}. Run build_graph first.")
    if not dataset_path.exists():
        raise FileNotFoundError(f"Missing {dataset_path}. Run build_dataset first.")

    graph_data = torch.load(graph_path, weights_only=False)
    tickers = list(graph_data["tickers"])
    num_nodes = len(tickers)

    if feature_mode == "price_only":
        feature_cols = PRICE_FEATURES
    elif feature_mode == "all":
        feature_cols = ALL_FEATURES
    else:
        raise ValueError(f"Unknown feature_mode='{feature_mode}'. Use 'price_only' or 'all'.")

    df = pd.read_parquet(dataset_path)

    # Order tickers strictly as defined in graph.pt so node indices 0..14 match edge_index
    ticker_order = {t: i for i, t in enumerate(tickers)}
    df["node_idx"] = df["ticker"].map(ticker_order)
    df = df.sort_values(["date", "node_idx"]).reset_index(drop=True)

    unique_dates = sorted(df["date"].unique())
    num_days = len(unique_dates)
    num_features = len(feature_cols)

    # Build dense tensors [T, N, F] and [T, N]
    X_raw = df[feature_cols].values.reshape(num_days, num_nodes, num_features).astype(np.float32)
    y_raw = df[TARGET_COL].values.reshape(num_days, num_nodes).astype(np.float32)
    splits = df.groupby("date")["split"].first().reindex(unique_dates).values

    # Fit StandardScaler STRICTLY on train split
    train_mask = splits == "train"
    scaler = StandardScaler()
    X_train_flat = X_raw[train_mask].reshape(-1, num_features)
    scaler.fit(X_train_flat)

    X_scaled = scaler.transform(X_raw.reshape(-1, num_features)).reshape(
        num_days, num_nodes, num_features
    ).astype(np.float32)

    # Build chronological window end indices (each window requires `lookback` days)
    train_idx = [t for t in range(lookback - 1, num_days) if splits[t] == "train"]
    val_idx = [t for t in range(lookback - 1, num_days) if splits[t] == "val"]
    test_idx = [t for t in range(lookback - 1, num_days) if splits[t] == "test"]

    train_ds = TemporalGraphDataset(X_scaled, y_raw, train_idx, lookback)
    val_ds = TemporalGraphDataset(X_scaled, y_raw, val_idx, lookback)
    test_ds = TemporalGraphDataset(X_scaled, y_raw, test_idx, lookback)

    # Shuffle only train batches (each item is already a complete causal sequence)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return graph_data, (train_loader, val_loader, test_loader), num_features, scaler


if __name__ == "__main__":
    graph_data, (tr_loader, va_loader, te_loader), n_feat, _ = load_graph_and_dataloaders(
        lookback=10, batch_size=32, feature_mode="all"
    )
    x_batch, y_batch = next(iter(tr_loader))
    print(f"Graph: {graph_data['num_nodes']} nodes | {graph_data['edge_index'].shape[1]} edges")
    print(f"Features: {n_feat} | Samples -> train={len(tr_loader.dataset)} | val={len(va_loader.dataset)} | test={len(te_loader.dataset)}")
    print(f"Batch shapes -> X: {tuple(x_batch.shape)} [B, T, N, F] | y: {tuple(y_batch.shape)} [B, N]")
