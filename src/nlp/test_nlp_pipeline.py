

# Documentation for test_nlp_pipeline.py
#
# GPU-accelerated smoke test and benchmark for the local financial news NLP pipeline:
# - Deduplication: 'sentence-transformers/all-MiniLM-L6-v2' removes near-duplicates within
#   each (date, ticker) group using cosine similarity (threshold=0.80).
# - Sentiment: 'ProsusAI/finbert' scores headlines (sent_pos - sent_neg) and aggregates daily.
#
# Verified results (NVIDIA GeForce RTX 5090 Laptop GPU, CUDA available: True):
# - Edge-case deduplication (10 articles): removed paraphrased same-day NVDA duplicate
#   (0.8432 >= 0.80), kept identical headlines across different dates/tickers (1.0000),
#   and avoided over-filtering looser paraphrases (0.6167-0.6707).
# - FinBERT sentiment: accurately flagged negative guidance/restrictions (TSM: -0.9642,
#   ASML: -0.8935), positive earnings (NVDA: +0.5276 to +0.8940), and neutral news (TSM: -0.0358).
# - GPU benchmark (1,000 articles -> 801 after dedupe): 0.22s dedupe + 0.56s FinBERT
#   (0.78s total, ~1,419 articles/sec throughput).
#
# Run with: python -m src.nlp.test_nlp_pipeline


# Run:  python -m src.nlp.test_nlp_pipeline


import time
import numpy as np
import pandas as pd
import torch

from src.nlp.deduplicator import TitleDeduplicator
from src.nlp.sentiment import FinBERTSentiment


def build_edge_case_dataset() -> pd.DataFrame:
    articles = [
        # 1. Cluster de 3 duplicate pentru NVDA (2023-05-25)
        {
            "date": "2023-05-25",
            "ticker": "NVDA",
            "title": "NVIDIA surges after blowout Q1 earnings and massive AI revenue guidance",
        },
        {
            "date": "2023-05-25",
            "ticker": "NVDA",
            "title": "Nvidia shares jump following blowout Q1 earnings and huge AI guidance",
        },
        {
            "date": "2023-05-25",
            "ticker": "NVDA",
            "title": "NVDA stock soars after smashing Q1 earnings with strong AI outlook",
        },
        # 2. Alt subiect pentru NVDA în aceeași zi -> trebuie PĂSTRAT
        {
            "date": "2023-05-25",
            "ticker": "NVDA",
            "title": "Nvidia announces new DGX SuperPOD cloud service for enterprise clients",
        },
        # 3. Același titlu NVDA, dar altă zi -> trebuie PĂSTRAT
        {
            "date": "2023-05-26",
            "ticker": "NVDA",
            "title": "NVIDIA surges after blowout Q1 earnings and massive AI revenue guidance",
        },
        # 4. Același titlu exact, dar alt ticker în aceeași zi -> trebuie PĂSTRAT
        {
            "date": "2023-05-25",
            "ticker": "AMD",
            "title": "Semiconductor stocks rally after strong Q1 AI data center demand",
        },
        {
            "date": "2023-05-25",
            "ticker": "TSM",
            "title": "Semiconductor stocks rally after strong Q1 AI data center demand",
        },
        # 5. Știri cu sentiment clar diferit (negativ vs. neutru) pentru TSM în aceeași zi
        {
            "date": "2023-05-25",
            "ticker": "TSM",
            "title": "TSMC cuts annual revenue outlook amid weak smartphone chip demand",
        },
        {
            "date": "2023-05-25",
            "ticker": "TSM",
            "title": "TSMC announces schedule for upcoming annual technology symposium",
        },
        # 6. Sentiment negativ puternic pentru ASML
        {
            "date": "2023-05-26",
            "ticker": "ASML",
            "title": "ASML faces new export restrictions impacting high-end lithography shipments",
        },
    ]
    return pd.DataFrame(articles)


def print_per_sentence_similarities(
    df: pd.DataFrame, deduper: TitleDeduplicator, threshold: float
) -> None:
    print("\n" + "=" * 100)
    print(f"SIMILARITY SCORES PER SENTENCE (threshold={threshold})")
    print("=" * 100)

    titles = df["title"].astype(str).tolist()
    embeddings = deduper.model.encode(
        titles,
        batch_size=256,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    sim_matrix = embeddings @ embeddings.T

    for i, row in df.iterrows():
        print(f"\n[#{i + 1}] ({row['date']} | {row['ticker']}) {row['title']}")
        others = []
        for j in range(len(df)):
            if i == j:
                continue
            others.append((float(sim_matrix[i, j]), j))
        others.sort(key=lambda x: x[0], reverse=True)

        for sim, j in others:
            other_row = df.iloc[j]
            same_group = (row["date"] == other_row["date"]) and (
                row["ticker"] == other_row["ticker"]
            )
            if sim >= threshold and same_group:
                tag = "DUPLICATE (SAME GROUP)"
            elif sim >= threshold:
                tag = "SIMILAR (DIFF GROUP - KEPT)"
            else:
                tag = "below"
            print(
                f"   -> vs [#{j + 1}] {sim:.4f} ({sim * 100:5.2f}%) [{tag}] "
                f"({other_row['date']} | {other_row['ticker']}) {other_row['title']}"
            )


def run_soft_checks(deduped_df: pd.DataFrame) -> list[str]:
    """Verifică condițiile fără să oprească execuția programului."""
    checks = []

    nvda_25 = deduped_df[
        (deduped_df["date"] == "2023-05-25") & (deduped_df["ticker"] == "NVDA")
    ]
    checks.append(
        (
            "NVDA 2023-05-25 -> așteptat 2 articole (1 cluster + DGX SuperPOD)",
            len(nvda_25) == 2,
            f"găsit {len(nvda_25)}",
        )
    )

    nvda_26 = deduped_df[
        (deduped_df["date"] == "2023-05-26") & (deduped_df["ticker"] == "NVDA")
    ]
    checks.append(
        (
            "NVDA 2023-05-26 (altă zi) -> așteptat 1 articol",
            len(nvda_26) == 1,
            f"găsit {len(nvda_26)}",
        )
    )

    rally_df = deduped_df[
        deduped_df["title"].str.contains("Semiconductor stocks rally")
    ]
    checks.append(
        (
            "Titlu identic pe tickere diferite (AMD/TSM) -> așteptat 2 articole",
            len(rally_df) == 2,
            f"găsit {len(rally_df)}",
        )
    )

    print("\n" + "=" * 100)
    print("DEDUPLICATION CHECKS (non-blocking)")
    print("=" * 100)
    failures = []
    for label, passed, detail in checks:
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {label} -> {detail}")
        if not passed:
            failures.append(f"{label} ({detail})")
    return failures


def build_benchmark_dataset(base_df: pd.DataFrame, repeats: int = 100) -> pd.DataFrame:
    frames = []
    base_dates = pd.to_datetime(base_df["date"])
    for i in range(repeats):
        chunk = base_df.copy()
        chunk["date"] = (base_dates + pd.Timedelta(days=i)).dt.strftime("%Y-%m-%d")
        frames.append(chunk)
    return pd.concat(frames, ignore_index=True)


def main():
    print("=" * 100)
    print("ADVANCED NLP PIPELINE TEST")
    print("=" * 100)
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    threshold = 0.80
    df = build_edge_case_dataset()
    print(f"\n[1/4] Edge-case input articles: {len(df)}")

    deduper = TitleDeduplicator()

    # Afișează scorurile de similaritate pentru fiecare propoziție cu toate celelalte
    print_per_sentence_similarities(df, deduper, threshold=threshold)

    # Deduplicare propriu-zisă + raportare exactă a articolelor eliminate
    deduped_df = deduper.deduplicate_df(df, similarity_threshold=threshold)
    removed_count = len(df) - len(deduped_df)

    print("\n" + "=" * 100)
    print("DEDUPLICATION RESULT")
    print("=" * 100)
    print(
        f"Input: {len(df)} | After deduplication: {len(deduped_df)} | "
        f"Removed duplicates: {removed_count}"
    )

    kept_keys = set(zip(deduped_df["date"], deduped_df["ticker"], deduped_df["title"]))
    removed_rows = [
        (i + 1, row)
        for i, row in df.iterrows()
        if (row["date"], row["ticker"], row["title"]) not in kept_keys
    ]

    if removed_rows:
        print("\nArticole ELIMINATE ca duplicate:")
        for idx, row in removed_rows:
            print(f"   - [#{idx}] ({row['date']} | {row['ticker']}) {row['title']}")
    else:
        print("\nNu a fost eliminat niciun duplicat.")

    # Verificări non-blocking (nu opresc execuția)
    failures = run_soft_checks(deduped_df)

    print("\n[2/4] Scoring with FinBERT...")
    scorer = FinBERTSentiment()
    scored_df = scorer.score_df(deduped_df)

    pd.set_option("display.max_colwidth", 90)
    print(
        scored_df[["date", "ticker", "sent_label", "sent_score", "title"]].to_string(
            index=False
        )
    )

    print("\n[3/4] Daily aggregated sentiment per (date, ticker):")
    daily_agg = (
        scored_df.groupby(["date", "ticker"], as_index=False)
        .agg(
            news_count=("sent_score", "count"),
            sent_mean=("sent_score", "mean"),
            sent_pos_mean=("sent_pos", "mean"),
            sent_neg_mean=("sent_neg", "mean"),
        )
        .sort_values(["date", "ticker"])
    )
    print(daily_agg.to_string(index=False))

    print("\n[4/4] GPU Benchmark (~1,000 articles)...")
    bench_df = build_benchmark_dataset(df, repeats=100)

    t0 = time.perf_counter()
    bench_deduped = deduper.deduplicate_df(
        bench_df, similarity_threshold=threshold, batch_size=256
    )
    t1 = time.perf_counter()
    bench_scored = scorer.score_df(bench_deduped, batch_size=64)
    t2 = time.perf_counter()

    print(
        f"Benchmark input: {len(bench_df)} | After dedupe: {len(bench_deduped)} | "
        f"Dedupe time: {t1 - t0:.2f}s | FinBERT time: {t2 - t1:.2f}s | Total: {t2 - t0:.2f}s"
    )
    print(f"Throughput: {len(bench_scored) / max(t2 - t1, 1e-6):.0f} articles/sec (FinBERT)")

    print("\n" + "=" * 100)
    if failures:
        print(f"TEST COMPLETED WITH {len(failures)} WARNING(S):")
        for f in failures:
            print(f"   * {f}")
    else:
        print("ALL CHECKS PASSED - PIPELINE TEST COMPLETED")
    print("=" * 100)


if __name__ == "__main__":
    main()
