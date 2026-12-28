# Documentation for build_graph.py
# src/data_pipeline/build_graph.py reads the company relationship table from data/edges.csv,
# maps each ticker to its integer node index (0..14) defined in src/config.py, and saves
# a PyTorch Geometric-ready graph dictionary (edge_index, edge_weight, edge_type, node_mapping)
# to data/graph.pt.

import pandas as pd
import torch

from src.config import DATA_DIR, TICKERS

RELATION_TO_ID = {
    "supplier": 0,
    "competitor": 1,
    "partner": 2,
}


def build_graph(make_undirected: bool = True) -> dict:
    edges_path = DATA_DIR / "edges.csv"
    if not edges_path.exists():
        raise FileNotFoundError(
            f"Missing {edges_path}. Please create data/edges.csv first."
        )

    df = pd.read_csv(edges_path)
    ticker_to_idx = {ticker: idx for idx, ticker in enumerate(TICKERS)}

    src_list = []
    dst_list = []
    weight_list = []
    type_list = []

    for _, row in df.iterrows():
        src = str(row["source"]).strip()
        dst = str(row["target"]).strip()
        rel = str(row["relation"]).strip().lower()
        weight = float(row["weight"])

        if src not in ticker_to_idx or dst not in ticker_to_idx:
            print(f"[WARNING] Skipping unknown edge: {src} -> {dst}")
            continue

        s_idx = ticker_to_idx[src]
        d_idx = ticker_to_idx[dst]
        r_id = RELATION_TO_ID.get(rel, 0)

        src_list.append(s_idx)
        dst_list.append(d_idx)
        weight_list.append(weight)
        type_list.append(r_id)

        # For volatility propagation, adding reverse edges allows bidirectional message passing
        if make_undirected:
            src_list.append(d_idx)
            dst_list.append(s_idx)
            weight_list.append(weight)
            type_list.append(r_id)

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    edge_weight = torch.tensor(weight_list, dtype=torch.float32)
    edge_type = torch.tensor(type_list, dtype=torch.long)

    graph_data = {
        "num_nodes": len(TICKERS),
        "tickers": TICKERS,
        "ticker_to_idx": ticker_to_idx,
        "edge_index": edge_index,
        "edge_weight": edge_weight,
        "edge_type": edge_type,
        "relation_to_id": RELATION_TO_ID,
    }

    output_path = DATA_DIR / "graph.pt"
    torch.save(graph_data, output_path)

    print(f"Successfully saved: {output_path}")
    print(f"Nodes: {len(TICKERS)} | Edges: {edge_index.shape[1]} (undirected={make_undirected})")
    return graph_data


if __name__ == "__main__":
    build_graph(make_undirected=True)


# Run with: python -m src.data_pipeline.build_graph
