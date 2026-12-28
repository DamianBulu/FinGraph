# app.py
#
# FinGraph — Explainable Volatility Risk Dashboard (Streamlit + PyVis)
# Loads GAT attention artifacts from data/gat_artifacts_price_only.pt
#
# Install deps (if needed): pip install streamlit pyvis plotly
# Run with: streamlit run app/dashboard.py

from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
import torch
from pyvis.network import Network

# --- Page Config ---
st.set_page_config(
    page_title="FinGraph | GAT Volatility Risk Dashboard",
    page_icon="",
    layout="wide",
)
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
ARTIFACT_PATH = DATA_DIR / "gat_artifacts_price_only.pt"
DATASET_PATH = DATA_DIR / "dataset.parquet"


@st.cache_data
def load_artifacts():
    if not ARTIFACT_PATH.exists():
        return None
    # weights_only=False because the dict stores numpy arrays and strings
    data = torch.load(ARTIFACT_PATH, map_location="cpu", weights_only=False)
    return data


@st.cache_data
def load_test_dates(expected_len: int):
    """Aligns the prediction rows with real trading dates from dataset.parquet."""
    if DATASET_PATH.exists():
        df = pd.read_parquet(DATASET_PATH)
        if "split" in df.columns and "date" in df.columns:
            dates = sorted(df.loc[df["split"] == "test", "date"].unique())
            if len(dates) >= expected_len:
                return [pd.to_datetime(d).strftime("%Y-%m-%d") for d in dates[-expected_len:]]
    return [f"Test Day {i + 1}" for i in range(expected_len)]


def risk_color(score_0_100: float) -> str:
    """Maps a 0–100 Risk Score to a traffic-light color."""
    if score_0_100 < 35:
        return "#2ecc71"  # Low risk (green)
    if score_0_100 < 70:
        return "#f39c12"  # Medium risk (amber)
    return "#e74c3c"      # High risk (red)


def build_pyvis_graph(
    tickers: list,
    edge_index: np.ndarray,
    edge_attn: np.ndarray,
    node_preds: np.ndarray,
    node_risks: np.ndarray,
    selected_ticker: str,
    hide_self_loops: bool = True,
    min_attn: float = 0.0,
) -> str:
    net = Network(height="560px", width="100%", directed=True, bgcolor="#0e1117", font_color="white")
    net.barnes_hut(gravity=-3500, central_gravity=0.35, spring_length=160, spring_strength=0.04)

    # Add nodes
    for i, ticker in enumerate(tickers):
        risk = float(node_risks[i])
        pred_vol = float(node_preds[i])
        color = risk_color(risk)
        size = 20 + (risk / 100.0) * 25
        border_width = 4 if ticker == selected_ticker else 1.5

        title = (
            f"<b>{ticker}</b><br>"
            f"Predicted 5d Vol: {pred_vol:.4f}<br>"
            f"Risk Score: {risk:.1f}/100"
        )
        net.add_node(
            i,
            label=ticker,
            title=title,
            size=size,
            color={"background": color, "border": "#ffffff" if ticker == selected_ticker else color},
            borderWidth=border_width,
        )

    # Normalize edge thickness relative to visible edges
    max_w = float(np.max(edge_attn)) if len(edge_attn) > 0 and np.max(edge_attn) > 0 else 1.0

    for e_idx in range(edge_index.shape[1]):
        src = int(edge_index[0, e_idx])
        dst = int(edge_index[1, e_idx])
        w = float(edge_attn[e_idx])

        if hide_self_loops and src == dst:
            continue
        if w < min_attn:
            continue

        width = 1.0 + (w / max_w) * 7.5
        is_incoming_to_selected = tickers[dst] == selected_ticker
        edge_color = "#00d4ff" if is_incoming_to_selected else "rgba(180, 190, 210, 0.35)"

        net.add_edge(
            src,
            dst,
            value=width,
            width=width,
            color=edge_color,
            title=f"{tickers[src]} → {tickers[dst]} | GAT α = {w:.4f}",
            arrows="to",
        )

    return net.generate_html()


def get_incoming_explanations(
    tickers: list,
    edge_index: np.ndarray,
    edge_attn: np.ndarray,
    node_preds: np.ndarray,
    target_ticker: str,
) -> pd.DataFrame:
    target_idx = tickers.index(target_ticker)
    rows = []
    for e_idx in range(edge_index.shape[1]):
        src = int(edge_index[0, e_idx])
        dst = int(edge_index[1, e_idx])
        if dst == target_idx:
            src_name = tickers[src]
            rows.append(
                {
                    "Source": f"{src_name} (self-loop)" if src == dst else src_name,
                    "Attention (α)": float(edge_attn[e_idx]),
                    "Source Pred Vol": float(node_preds[src]),
                    "Is Self": src == dst,
                }
            )
    df = pd.DataFrame(rows).sort_values("Attention (α)", ascending=False).reset_index(drop=True)
    if not df.empty:
        total = df["Attention (α)"].sum()
        df["Share (%)"] = (df["Attention (α)"] / total * 100.0) if total > 0 else 0.0
    return df


# --- Main App ---
st.title("FinGraph — Explainable Volatility Risk Dashboard")
st.caption("Model de referință: **GAT_Compact_Ens5_PriceVIX** (GRU + GATConv, HAR-RV + VIX, fără știri) | Orizont: **5 zile**")

artifacts = load_artifacts()
if artifacts is None:
    st.error(f"Nu am găsit fișierul `{ARTIFACT_PATH}`. Rulează întâi `python -m src.ml.train_gat`.")
    st.stop()

tickers = list(artifacts["tickers"])
edge_index = artifacts["edge_index"].numpy() if torch.is_tensor(artifacts["edge_index"]) else np.array(artifacts["edge_index"])
test_preds = np.array(artifacts["test_preds"])        # [days, N]
test_true = np.array(artifacts["test_true"])          # [days, N]
test_attn = np.array(artifacts["test_attention"])     # [days, num_edges]
mean_attn = np.array(artifacts["mean_attention"])     # [num_edges]
test_metrics = artifacts.get("test_metrics", {})
val_rmse = artifacts.get("val_rmse", None)

num_days = test_preds.shape[0]
dates = load_test_dates(num_days)

# Percentile-based Risk Score (0-100) across the test set for each stock
all_flat = test_preds.reshape(-1)
p5, p95 = float(np.percentile(all_flat, 5)), float(np.percentile(all_flat, 95))
risk_scores = np.clip((test_preds - p5) / max(p95 - p5, 1e-8) * 100.0, 0.0, 100.0)

# --- Sidebar Controls ---
st.sidebar.header(" Controale")
view_mode = st.sidebar.radio("Ponderi de atenție afișate:", ["Zi selectată (dinamic)", "Media pe tot Test-ul"])
day_idx = st.sidebar.slider("Selectează ziua (Test 2023)", 0, num_days - 1, num_days - 1)
st.sidebar.markdown(f"**Data selectată:** `{dates[day_idx]}`")

selected_ticker = st.sidebar.selectbox("Companie analizată (Explanation Panel)", tickers, index=tickers.index("NVDA") if "NVDA" in tickers else 0)
hide_self_loops = st.sidebar.checkbox("Ascunde self-loops în graf", value=True)
min_attn = st.sidebar.slider("Filtru minim atenție (α)", 0.0, 0.5, 0.0, 0.01)

active_attn = mean_attn if view_mode == "Media pe tot Test-ul" else test_attn[day_idx]

if view_mode == "Media pe tot Test-ul":
    day_preds = test_preds.mean(axis=0)
    day_true = test_true.mean(axis=0)
    day_risks = risk_scores.mean(axis=0)
else:
    day_preds = test_preds[day_idx]
    day_true = test_true[day_idx]
    day_risks = risk_scores[day_idx]


# --- Top KPI Row ---
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Val RMSE (2022–23)", f"{val_rmse:.6f}" if val_rmse is not None else "—")
k2.metric("Test RMSE (2023)", f"{test_metrics.get('RMSE', 0):.6f}")
k3.metric("Test MAE", f"{test_metrics.get('MAE', 0):.6f}")
k4.metric("Test R²", f"{test_metrics.get('R2', 0):.4f}")
k5.metric("Spearman Rank", f"{test_metrics.get('Spearman', 0):.4f}")

st.divider()

# --- Main Tabs ---
tab_graph, tab_series, tab_compare = st.tabs([
    " Graf Atenție GAT & Explicații",
    " Predicție vs. Realitate (2023)",
    " Tabel Comparativ Modele",
])

with tab_graph:
    col_left, col_right = st.columns([1.65, 1.0])

    with col_left:
        st.subheader(f"Graful relațiilor ({view_mode} — `{dates[day_idx]}`)")
        st.caption("Culoarea nodului = **Risk Score (0–100)** | Grosimea muchiei = **ponderea de atenție GAT (α)** | Albastru = influențe către compania selectată")
        html_graph = build_pyvis_graph(
            tickers=tickers,
            edge_index=edge_index,
            edge_attn=active_attn,
            node_preds=day_preds,
            node_risks=day_risks,
            selected_ticker=selected_ticker,
            hide_self_loops=hide_self_loops,
            min_attn=min_attn,
        )
        components.html(html_graph, height=580, scrolling=False)

    with col_right:
        t_idx = tickers.index(selected_ticker)
        st.subheader(f" Panou Explicații — {selected_ticker}")

        c_a, c_b, c_c = st.columns(3)
        c_a.metric("Risk Score", f"{day_risks[t_idx]:.1f}/100")
        c_b.metric("Vol. Prezisă (5d)", f"{day_preds[t_idx]:.4f}")
        c_c.metric("Vol. Reală (5d)", f"{day_true[t_idx]:.4f}")

        exp_df = get_incoming_explanations(tickers, edge_index, active_attn, day_preds, selected_ticker)
        if not exp_df.empty:
            top_neighbors = exp_df[~exp_df["Is Self"]].head(3)
            if not top_neighbors.empty:
                summary_parts = [
                    f"**{r['Source']}** ({r['Share (%)']:.1f}%)" for _, r in top_neighbors.iterrows()
                ]
                st.info(
                    f"În **{dates[day_idx]}**, cea mai mare influență asupra riscului pentru **{selected_ticker}** "
                    f"vine de la: " + ", ".join(summary_parts) + "."
                )

            st.markdown("**Top vecini după ponderea de atenție GAT ($\alpha_{ij}$):**")
            show_df = exp_df[["Source", "Attention (α)", "Share (%)", "Source Pred Vol"]].copy()
            st.dataframe(
                show_df.style.format({
                    "Attention (α)": "{:.4f}",
                    "Share (%)": "{:.1f}%",
                    "Source Pred Vol": "{:.4f}",
                }),
                use_container_width=True,
                hide_index=True,
            )

            # Bar chart of attention weights
            fig_bar = go.Figure(
                go.Bar(
                    x=show_df["Share (%)"][::-1],
                    y=show_df["Source"][::-1],
                    orientation="h",
                    marker_color="#00d4ff",
                )
            )
            fig_bar.update_layout(
                title=f"Distribuția atenției către {selected_ticker} (%)",
                xaxis_title="Pondere relativă (%)",
                height=260,
                margin=dict(l=10, r=10, t=35, b=10),
                template="plotly_dark",
            )
            st.plotly_chart(fig_bar, use_container_width=True)

with tab_series:
    t_idx = tickers.index(selected_ticker)
    st.subheader(f"Volatilitate prezisă vs. realizată (5 zile) — {selected_ticker}")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates, y=test_true[:, t_idx], name="Realizat (target_vol_5d)", line=dict(color="#e74c3c", width=2)))
    fig.add_trace(go.Scatter(x=dates, y=test_preds[:, t_idx], name="Prezis (GAT_Compact_Ens5_PriceVIX)", line=dict(color="#00d4ff", width=2)))
    fig.update_layout(
        xaxis_title="Data",
        yaxis_title="Volatilitate pe 5 zile",
        height=440,
        template="plotly_dark",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)

with tab_compare:
    st.subheader("Comparație finală a modelelor (sortate după Test RMSE)")
    comp_rows = [
        {"Model": "XGBoost_HAR_VIX_Graph", "Feature Set": "HAR + VIX + Graph (+ Sent)", "Val_RMSE": 0.011843, "RMSE": 0.009701, "MAE": 0.007115, "R2": 0.097177, "Spearman": None},
        {"Model": "Ridge_HAR_VIX_Graph", "Feature Set": "HAR + VIX + Graph (+ Sent)", "Val_RMSE": 0.011581, "RMSE": 0.009739, "MAE": 0.007173, "R2": 0.090254, "Spearman": None},
        {"Model": "GAT_Compact_Ens5_PriceVIX ★", "Feature Set": "HAR + VIX + Graph (Price only)", "Val_RMSE": 0.011426, "RMSE": 0.009793, "MAE": 0.007066, "R2": 0.079999, "Spearman": 0.387422},
        {"Model": "GNN_Compact_Ens5_PriceVIX (GCN)", "Feature Set": "HAR + VIX + Graph (Price only)", "Val_RMSE": 0.011369, "RMSE": 0.009850, "MAE": 0.007263, "R2": 0.069240, "Spearman": None},
        {"Model": "GNN_Compact_Ens5_All (GCN)", "Feature Set": "All (+ News/Sentiment)", "Val_RMSE": 0.011963, "RMSE": 0.010093, "MAE": 0.007499, "R2": 0.022909, "Spearman": None},
        {"Model": "GAT_Compact_Ens5_All", "Feature Set": "All (+ News/Sentiment)", "Val_RMSE": 0.011756, "RMSE": 0.010437, "MAE": 0.008147, "R2": -0.044989, "Spearman": 0.255478},
    ]
    comp_df = pd.DataFrame(comp_rows)
    st.dataframe(
        comp_df.style.format({
            "Val_RMSE": "{:.6f}",
            "RMSE": "{:.6f}",
            "MAE": "{:.6f}",
            "R2": "{:.4f}",
            "Spearman": lambda x: "—" if pd.isna(x) else f"{x:.4f}",
        }),
        use_container_width=True,
        hide_index=True,
    )

    fig_rmse = go.Figure(
        go.Bar(
            x=comp_df["Model"],
            y=comp_df["RMSE"],
            marker_color=["#f39c12", "#7f8c8d", "#00d4ff", "#2ecc71", "#e67e22", "#e74c3c"],
        )
    )
    fig_rmse.update_layout(
        title="Test RMSE pe modele (mai mic = mai bun)",
        yaxis_title="Test RMSE",
        height=340,
        template="plotly_dark",
    )
    st.plotly_chart(fig_rmse, use_container_width=True)
