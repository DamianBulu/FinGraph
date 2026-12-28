import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_FINBERT = "ProsusAI/finbert"


class FinBERTSentiment:
    def __init__(self, model_name: str = DEFAULT_FINBERT, device: str | None = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        print(f"Loading FinBERT '{model_name}' on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device)
        self.model.eval()

        # Map label indices dynamically from model config
        id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
        self.pos_idx = next(i for i, lbl in id2label.items() if "pos" in lbl)
        self.neg_idx = next(i for i, lbl in id2label.items() if "neg" in lbl)
        self.neu_idx = next(i for i, lbl in id2label.items() if "neu" in lbl)

    def score_titles(self, titles: list[str], batch_size: int = 64, max_length: int = 128) -> pd.DataFrame:
        if not titles:
            return pd.DataFrame(columns=["sent_pos", "sent_neg", "sent_neu", "sent_score", "sent_label"])

        all_probs = []
        with torch.inference_mode():
            for start in range(0, len(titles), batch_size):
                batch = titles[start : start + batch_size]
                inputs = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                ).to(self.device)

                logits = self.model(**inputs).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
                all_probs.append(probs)

        import numpy as np
        probs_arr = np.vstack(all_probs)

        pos = probs_arr[:, self.pos_idx]
        neg = probs_arr[:, self.neg_idx]
        neu = probs_arr[:, self.neu_idx]
        score = pos - neg

        labels = []
        for p, n, u in zip(pos, neg, neu):
            if p >= n and p >= u:
                labels.append("positive")
            elif n >= p and n >= u:
                labels.append("negative")
            else:
                labels.append("neutral")

        return pd.DataFrame(
            {
                "sent_pos": pos,
                "sent_neg": neg,
                "sent_neu": neu,
                "sent_score": score,
                "sent_label": labels,
            }
        )

    def score_df(self, df: pd.DataFrame, batch_size: int = 64) -> pd.DataFrame:
        if df.empty:
            return df.copy()
        scores = self.score_titles(df["title"].astype(str).tolist(), batch_size=batch_size)
        return pd.concat([df.reset_index(drop=True), scores], axis=1)
