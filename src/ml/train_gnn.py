# src/ml/train_gnn.py
#
# Trains a Spatio-Temporal GNN (GRU + GCNConv) to predict 5-day forward realized
# volatility (target_vol_5d) across all 15 tech tickers using PyTorch Geometric.
#
# Features:
#   - Uses GPU (CUDA) automatically when available.
#   - Strict early stopping on the validation split (no test leakage).
#   - Runs an ablation study: GNN_Price_only vs. GNN_Price+Sentiment.
#   - Saves results to data/gnn_results.csv and compares against data/baselines_results.csv.
#
# Run with: python -m src.ml.train_gnn

import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch_geometric.nn import GCNConv

from src.config import DATA_DIR
from src.ml.dataset_gnn import load_graph_and_dataloaders


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SpatioTemporalGNN(nn.Module):
    """
    1. GRU encodes each node's temporal sequence [lookback, F] -> [hidden_dim].
    2. GCNConv propagates information across supplier/competitor/partner edges.
    3. Residual connection + MLP head outputs predicted volatility per node.
    """

    def __init__(self, in_features: int, hidden_dim: int = 32, dropout: float = 0.2):
        super().__init__()
        self.gru = nn.GRU(
            input_size=in_features,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.gcn1 = GCNConv(hidden_dim, hidden_dim)
        self.gcn2 = GCNConv(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x_seq: torch.Tensor, edge_index: torch.Tensor, edge_weight: torch.Tensor) -> torch.Tensor:
        # x_seq: [B, T, N, F]
        B, T, N, F = x_seq.shape

        # Reshape for GRU: treat each (batch, node) pair as an independent sequence
        x_temp = x_seq.permute(0, 2, 1, 3).reshape(B * N, T, F)
        gru_out, _ = self.gru(x_temp)
        h = gru_out[:, -1, :]  # [B * N, hidden_dim] (last time step)
        h_res = h.view(B, N, -1)

        # Apply GCNConv across each graph in the batch
        gcn_outputs = []
        for b in range(B):
            hb = h_res[b]  # [N, hidden_dim]
            hb = self.relu(self.gcn1(hb, edge_index, edge_weight))
            hb = self.dropout(hb)
            hb = self.gcn2(hb, edge_index, edge_weight)
            hb = self.norm(hb + h_res[b])  # residual skip connection
            gcn_outputs.append(hb)

        h_out = torch.stack(gcn_outputs, dim=0)  # [B, N, hidden_dim]
        pred = self.head(h_out).squeeze(-1)  # [B, N]
        return pred


def evaluate_model(
    model: nn.Module,
    loader,
    edge_index: torch.Tensor,
    edge_weight: torch.Tensor,
    device: torch.device,
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    model.eval()
    preds, trues = [], []

    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_pred = model(x_batch, edge_index, edge_weight)
            preds.append(y_pred.cpu().numpy())
            trues.append(y_batch.numpy())

    y_pred_all = np.concatenate(preds, axis=0).reshape(-1)
    y_true_all = np.concatenate(trues, axis=0).reshape(-1)

    rmse = float(np.sqrt(mean_squared_error(y_true_all, y_pred_all)))
    mae = float(mean_absolute_error(y_true_all, y_pred_all))
    r2 = float(r2_score(y_true_all, y_pred_all))
    return rmse, mae, r2, y_true_all, y_pred_all


def train_one_experiment(
    feature_mode: str,
    lookback: int = 10,
    hidden_dim: int = 32,
    dropout: float = 0.2,
    lr: float = 1e-3,
    weight_decay: float = 1e-3,
    epochs: int = 80,
    patience: int = 15,
    batch_size: int = 32,
    seed: int = 42,
) -> dict:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    graph_data, (train_loader, val_loader, test_loader), num_features, _ = (
        load_graph_and_dataloaders(
            lookback=lookback,
            batch_size=batch_size,
            feature_mode=feature_mode,
        )
    )

    edge_index = graph_data["edge_index"].to(device)
    edge_weight = graph_data["edge_weight"].to(device)

    model = SpatioTemporalGNN(
        in_features=num_features,
        hidden_dim=hidden_dim,
        dropout=dropout,
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_rmse = float("inf")
    best_state = None
    best_epoch = 0
    epochs_no_improve = 0

    label = "Price_only" if feature_mode == "price_only" else "Price+Sentiment"
    print(f"\n=== Training SpatioTemporalGNN ({label}) on {device} ===")

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            y_pred = model(x_batch, edge_index, edge_weight)
            loss = criterion(y_pred, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(loss.item())

        val_rmse, _, _, _, _ = evaluate_model(model, val_loader, edge_index, edge_weight, device)

        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epoch % 10 == 0 or epoch == 1:
            train_rmse = float(np.sqrt(np.mean(train_losses)))
            print(f"Epoch {epoch:03d} | Train RMSE: {train_rmse:.6f} | Val RMSE: {val_rmse:.6f} | Best: {best_val_rmse:.6f} (ep {best_epoch})")

        if epochs_no_improve >= patience:
            print(f"Early stopping at epoch {epoch} (best epoch: {best_epoch}, Val RMSE: {best_val_rmse:.6f})")
            break

    # Load best checkpoint and evaluate on Test set
    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    ckpt_path = DATA_DIR / f"gnn_{feature_mode}.pt"
    torch.save(best_state, ckpt_path)

    test_rmse, test_mae, test_r2, _, _ = evaluate_model(model, test_loader, edge_index, edge_weight, device)
    print(f"Saved best model to {ckpt_path}")
    print(f"Test Results ({label}) -> RMSE: {test_rmse:.6f} | MAE: {test_mae:.6f} | R2: {test_r2:.6f}")

    return {
        "Model": f"GNN_GRU_GCN_{label}",
        "Features": label,
        "Val_RMSE": best_val_rmse,
        "RMSE": test_rmse,
        "MAE": test_mae,
        "R2": test_r2,
        "Best_Params": f"lookback={lookback}, hidden={hidden_dim}, dropout={dropout}, lr={lr}, best_epoch={best_epoch}",
    }


def main():
    results = []
    for mode in ["price_only", "all"]:
        res = train_one_experiment(feature_mode=mode)
        results.append(res)

    gnn_df = pd.DataFrame(results)
    gnn_out = DATA_DIR / "gnn_results.csv"
    gnn_df.to_csv(gnn_out, index=False)

    # Compare directly with baselines if available
    baselines_path = DATA_DIR / "baselines_results.csv"
    if baselines_path.exists():
        baselines_df = pd.read_csv(baselines_path)
        combined = pd.concat([baselines_df, gnn_df], ignore_index=True)
    else:
        combined = gnn_df

    combined = combined.sort_values("RMSE").reset_index(drop=True)
    print("\n--- Final Comparison: Baselines vs. Spatio-Temporal GNN (sorted by Test RMSE) ---")
    print(combined[["Model", "Features", "Val_RMSE", "RMSE", "MAE", "R2"]].to_string(index=False))
    print(f"\nSaved GNN results to: {gnn_out}")


if __name__ == "__main__":
    main()
