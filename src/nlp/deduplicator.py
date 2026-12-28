
# Documentation for deduplicator.py
# src/nlp/deduplicator.py removes semantically duplicate news titles (same event reported with
# slightly different wording) using SentenceTransformer embeddings ('all-MiniLM-L6-v2').
# Deduplication is strictly applied within each (date, ticker) group so legitimate news for
# different companies or trading days is preserved.
#
# Key methods:
# - __init__: loads the embedding model onto GPU (CUDA) if available, otherwise CPU.
# - deduplicate_df: encodes titles into normalized vectors, computes cosine similarity
#   per (date, ticker) group, and drops titles above similarity_threshold (default 0.85).
#
# Note: This is a helper module and is not meant to be run standalone.



import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class TitleDeduplicator:
    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        print(f"Loading deduplication model '{model_name}' on {self.device}...")
        self.model = SentenceTransformer(model_name, device=self.device)

    def deduplicate_df(
        self,
        df: pd.DataFrame,
        similarity_threshold: float = 0.80,
        batch_size: int = 256,
    ) -> pd.DataFrame:
        """
        Drops near-duplicate titles within each (date, ticker) group using cosine similarity.
        """
        if df.empty:
            return df.copy()

        df = df.reset_index(drop=True).copy()
        titles = df["title"].astype(str).tolist()

        embeddings = self.model.encode(
            titles,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=len(titles) > 1000,
        )

        keep_mask = np.ones(len(df), dtype=bool)

        for _, group_indices in df.groupby(["date", "ticker"]).indices.items():
            if len(group_indices) < 2:
                continue

            group_embs = embeddings[group_indices]
            # Matrix of cosine similarities (since embeddings are L2-normalized)
            sim_matrix = group_embs @ group_embs.T

            for i in range(1, len(group_indices)):
                # If similar to any earlier *kept* title in this group, drop it
                for j in range(i):
                    if keep_mask[group_indices[j]] and sim_matrix[i, j] >= similarity_threshold:
                        keep_mask[group_indices[i]] = False
                        break

        return df.loc[keep_mask].reset_index(drop=True)
