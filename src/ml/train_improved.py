# src/ml/train_improved.py
#
# Improved modeling pipeline combining HAR-RV, ^VIX macro volatility,
# explicit graph neighbor features, and a regularized 5-seed GNN ensemble.
#
# Run with: python -m src.ml.train_improved

import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch_geometric.nn import GCNConv
from xgboost import XGBRegressor

from src.config import DATA_DIR
from src.ml.dataset_gnn import ALL_FEATURES, PRICE_FEATURES, load_graph_and_dataloaders

TARGET_COL = "target_vol_5d"
TABULAR_FEATURES = PRICE_FEATURES + ["neighbor_vol_5d", "neighbor_sent_3d", "sent_mean_3d", "news_count_log"]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


class CompactSTGNN(nn.Module):
    """Regularized 1-layer GCN + GRU for small graphs (15 nodes)."""

    def __init__(self, in_features: int, hidden_dim: int = 16, dropout: float = 0.3):
        super().__init__()
        self.gru = nn.GRU(input_size=in_features, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        self.gcn = GCNConv(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x_seq: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor) -> torch.Tensor:
        B, T, N, F = x_seq.shape
        x_temp = x_seq.permute(0, 2, 1, 3).reshape(B * N, T, F)
        gru_out, _ = self.gru(x_temp)
        h0 = gru_out[:, -1, :].view(B, N, -1)

        outs = []
        for b in range(B):
            hb = torch.relu(self.gcn(h0[b], edge_index, edge_weight))
            hb = self.dropout(hb)
            hb = self.norm(hb + h0[b])
            outs.append(hb)

        h_out = torch.stack(outs, dim=0)
        return self.head(h_out).squeeze(-1)


def train_gnn_ensemble(feature_mode: str = "all", seeds=(42, 43, 44, 45, 46)):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    graph_data, (train_loader, val_loader, test_loader), num_features, _ = load_graph_and_dataloaders(
        lookback=10, batch_size=32, feature_mode=feature_mode
    )
    edge_index = graph_data["edge_index"].to(device)
    edge_weight = graph_data["edge_weight"].to(device)

    all_val_preds, all_test_preds = [], []
    y_val_true, y_test_true = None, None

    for seed in seeds:
        set_seed(seed)
        model = CompactSTGNN(in_features=num_features, hidden_dim=16, dropout=0.3).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
        criterion = nn.MSELoss()

        best_val = float("inf")
        best_state = None
        no_imp = 0

        for epoch in range(1, 81):
            model.train()
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                loss = criterion(model(xb, edge_index, edge_weight), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            model.eval()
            vp, vt = [], []
            with torch.no_grad():
                for xb, yb in val_loader:
                    vp.append(model(xb.to(device), edge_index, edge_weight).cpu().numpy())
                    vt.append(yb.numpy())
            vp = np.concatenate(vp).reshape(-1)
            vt = np.concatenate(vt).reshape(-1)
            val_rmse = float(np.sqrt(mean_squared_error(vt, vp)))

            if val_rmse < best_val:
                best_val = val_rmse
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
            if no_imp >= 12:
                break

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()

        vp, vt, tp, tt = [], [], [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                vp.append(model(xb.to(device), edge_index, edge_weight).cpu().numpy())
                vt.append(yb.numpy())
            for xb, yb in test_loader:
                tp.append(model(xb.to(device), edge_index, edge_weight).cpu().numpy())
                tt.append(yb.numpy())

        all_val_preds.append(np.concatenate(vp).reshape(-1))
        all_test_preds.append(np.concatenate(tp).reshape(-1))
        y_val_true = np.concatenate(vt).reshape(-1)
        y_test_true = np.concatenate(tt).reshape(-1)

    val_ens = np.mean(all_val_preds, axis=0)
    test_ens = np.mean(all_test_preds, axis=0)
    val_rmse = float(np.sqrt(mean_squared_error(y_val_true, val_ens)))
    m = compute_metrics(y_test_true, test_ens)
    return val_rmse, m


def main():
    df = pd.read_parquet(DATA_DIR / "dataset.parquet")
    tr = df[df["split"] == "train"]
    va = df[df["split"] == "val"]
    te = df[df["split"] == "test"]

    y_tr, y_va, y_te = tr[TARGET_COL].values, va[TARGET_COL].values, te[TARGET_COL].values
    results = []

    # 1. Ridge with HAR + VIX + Graph neighbors
    ridge = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=50.0))])
    ridge.fit(tr[TABULAR_FEATURES].values, y_tr)
    va_rmse = float(np.sqrt(mean_squared_error(y_va, ridge.predict(va[TABULAR_FEATURES].values))))
    results.append({"Model": "Ridge_HAR_VIX_Graph", "Val_RMSE": va_rmse, **compute_metrics(y_te, ridge.predict(te[TABULAR_FEATURES].values))})

    # 2. XGBoost with HAR + VIX + Graph neighbors
    xgb = XGBRegressor(
        n_estimators=500,
        max_depth=3,
        learning_rate=0.02,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        early_stopping_rounds=30,
        eval_metric="rmse",
        random_state=42,
        n_jobs=-1,
    )
    xgb.fit(tr[TABULAR_FEATURES].values, y_tr, eval_set=[(va[TABULAR_FEATURES].values, y_va)], verbose=False)
    va_rmse = float(np.sqrt(mean_squared_error(y_va, xgb.predict(va[TABULAR_FEATURES].values))))
    results.append({"Model": "XGBoost_HAR_VIX_Graph", "Val_RMSE": va_rmse, **compute_metrics(y_te, xgb.predict(te[TABULAR_FEATURES].values))})

    # 3. Compact GNN 5-seed Ensemble (Price+VIX+HAR vs All)
    for mode, name in [("price_only", "GNN_Compact_Ens5_PriceVIX"), ("all", "GNN_Compact_Ens5_All")]:
        print(f"Training {name}...")
        va_rmse, m = train_gnn_ensemble(feature_mode=mode)
        results.append({"Model": name, "Val_RMSE": va_rmse, **m})

    res_df = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)
    out_path = DATA_DIR / "improved_results.csv"
    res_df.to_csv(out_path, index=False)

    print("\n--- Improved Models Results (sorted by Test RMSE, lower is better) ---")
    print(res_df.to_string(index=False))
    print(f"\nOld best benchmark -> B4_XGBoost_Price_only: RMSE=0.010000 | R2=0.040655")
    print(f"Old GNN benchmark  -> GNN_GRU_GCN_Price_only: RMSE=0.010337 | R2=-0.024994")


if __name__ == "__main__":
    main()
