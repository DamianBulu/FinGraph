# src/ml/train_gat.py
#
# Spatio-Temporal GAT (GRU + GATConv) with 5-seed ensemble,
# Spearman correlation metric, and saved attention weights for XAI/Dashboard.
#
# Run with: python -m src.ml.train_gat

import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch_geometric.nn import GATConv

from src.config import DATA_DIR
from src.ml.dataset_gnn import load_graph_and_dataloaders


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    corr, _ = spearmanr(y_true, y_pred)
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "Spearman": float(corr),
    }


class CompactSTGAT(nn.Module):
    """Regularized GRU + 1-layer GATConv with attention weight extraction."""

    def __init__(self, in_features: int, hidden_dim: int = 16, dropout: float = 0.3, heads: int = 1):
        super().__init__()
        self.gru = nn.GRU(input_size=in_features, hidden_size=hidden_dim, num_layers=1, batch_first=True)
        self.gat = GATConv(
            in_channels=hidden_dim,
            out_channels=hidden_dim,
            heads=heads,
            concat=False,
            dropout=dropout,
            add_self_loops=True,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        x_seq: torch.Tensor,
        edge_index: torch.Tensor,
        return_attention: bool = False,
    ):
        B, T, N, F = x_seq.shape
        x_temp = x_seq.permute(0, 2, 1, 3).reshape(B * N, T, F)
        gru_out, _ = self.gru(x_temp)
        h0 = gru_out[:, -1, :].view(B, N, -1)

        outs = []
        attn_list = []
        attn_edge_index = None

        for b in range(B):
            if return_attention:
                hb, (ei, alpha) = self.gat(h0[b], edge_index, return_attention_weights=True)
                attn_edge_index = ei
                attn_list.append(alpha.mean(dim=-1))  # average over heads -> [num_edges]
            else:
                hb = self.gat(h0[b], edge_index)
            hb = torch.relu(hb)
            hb = self.dropout(hb)
            hb = self.norm(hb + h0[b])
            outs.append(hb)

        h_out = torch.stack(outs, dim=0)
        preds = self.head(h_out).squeeze(-1)

        if return_attention:
            attn_stack = torch.stack(attn_list, dim=0)  # [B, num_edges]
            return preds, attn_edge_index, attn_stack
        return preds


def train_gat_ensemble(feature_mode: str = "price_only", seeds=(42, 43, 44, 45, 46)):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training CompactSTGAT ({feature_mode}) on {device} with seeds={seeds}...")

    graph_data, (train_loader, val_loader, test_loader), num_features, _ = load_graph_and_dataloaders(
        lookback=10, batch_size=32, feature_mode=feature_mode
    )
    edge_index = graph_data["edge_index"].to(device)
    tickers = list(graph_data["tickers"])

    all_val_preds, all_test_preds, all_test_attn = [], [], []
    y_val_true, y_test_true = None, None
    saved_edge_index = None

    for seed in seeds:
        set_seed(seed)
        model = CompactSTGAT(in_features=num_features, hidden_dim=16, dropout=0.3, heads=1).to(device)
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
                loss = criterion(model(xb, edge_index), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            model.eval()
            vp, vt = [], []
            with torch.no_grad():
                for xb, yb in val_loader:
                    vp.append(model(xb.to(device), edge_index).cpu().numpy())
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

        vp, vt, tp, tt, attn_batches = [], [], [], [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                vp.append(model(xb.to(device), edge_index).cpu().numpy())
                vt.append(yb.numpy())
            for xb, yb in test_loader:
                preds, ei, alpha = model(xb.to(device), edge_index, return_attention=True)
                tp.append(preds.cpu().numpy())
                tt.append(yb.numpy())
                attn_batches.append(alpha.cpu().numpy())
                saved_edge_index = ei.cpu()

        all_val_preds.append(np.concatenate(vp))       # [num_val_days, N]
        all_test_preds.append(np.concatenate(tp))      # [num_test_days, N]
        all_test_attn.append(np.concatenate(attn_batches))  # [num_test_days, num_edges]
        y_val_true = np.concatenate(vt)
        y_test_true = np.concatenate(tt)

    val_ens = np.mean(all_val_preds, axis=0)
    test_ens = np.mean(all_test_preds, axis=0)
    test_attn_ens = np.mean(all_test_attn, axis=0)

    val_rmse = float(np.sqrt(mean_squared_error(y_val_true.reshape(-1), val_ens.reshape(-1))))
    metrics = compute_metrics(y_test_true.reshape(-1), test_ens.reshape(-1))

    # Save artifacts for Streamlit + PyVis dashboard
    artifacts = {
        "tickers": tickers,
        "edge_index": saved_edge_index,
        "test_preds": test_ens,           # [days, 15]
        "test_true": y_test_true,         # [days, 15]
        "test_attention": test_attn_ens,  # [days, num_edges]
        "mean_attention": np.mean(test_attn_ens, axis=0),
        "val_rmse": val_rmse,
        "test_metrics": metrics,
    }
    out_file = DATA_DIR / f"gat_artifacts_{feature_mode}.pt"
    torch.save(artifacts, out_file)
    print(f"Saved GAT artifacts to: {out_file}")

    return val_rmse, metrics


def main():
    results = []
    for mode, name in [("price_only", "GAT_Compact_Ens5_PriceVIX"), ("all", "GAT_Compact_Ens5_All")]:
        va_rmse, m = train_gat_ensemble(feature_mode=mode)
        results.append({"Model": name, "Val_RMSE": va_rmse, **m})

    res_df = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)
    res_df.to_csv(DATA_DIR / "gat_results.csv", index=False)

    print("\n--- GAT Results (sorted by Test RMSE, lower is better) ---")
    print(res_df.to_string(index=False))
    print("\nPrevious GNN (GCN) -> GNN_Compact_Ens5_PriceVIX: Val_RMSE=0.011369 | RMSE=0.009850 | R2=0.069240")
    print("Previous Best      -> XGBoost_HAR_VIX_Graph    : Val_RMSE=0.011843 | RMSE=0.009701 | R2=0.097177")


if __name__ == "__main__":
    main()
