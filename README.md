# FinGraph — Explainable Volatility Risk Dashboard

FinGraph is an explainable financial risk dashboard that forecasts **5-day forward realized volatility** for 15 technology, semiconductor, and infrastructure companies.

The project combines:
- Spatio-temporal Graph Neural Networks (GAT / GCN)
- Machine learning baselines (XGBoost, Ridge)
- Financial indicators and historical volatility
- News sentiment analysis using FinBERT
- Interactive visualizations with Streamlit, PyVis, and Plotly

## Dashboard Preview

### GAT Attention Graph & Explanations

Company relationship graph with attention weights, risk scores, and the most influential neighbors of the selected company.

![GAT attention graph and explanation panel](docs/dashboard.png)

### Predicted vs. Realized Volatility

5-day predicted and realized volatility over the 2023 test period, with the main model's metrics.

![Predicted vs. realized volatility](docs/predictions.png)

### Model Comparison

All evaluated models, sorted by test RMSE (lower is better).

![Model comparison table and chart](docs/model_comparison.png)

## 1. Project Overview

FinGraph analyzes relationships between companies and financial market data to estimate short-term volatility risk.

**Main features:**
- 5-day forward volatility forecasting
- Graph-based modeling of company relationships
- Historical volatility and VIX indicators
- Financial news sentiment analysis
- Explainable predictions using GAT attention weights
- Interactive risk visualization

## 2. Companies

The project covers 15 companies:

| Sector | Tickers |
|---|---|
| Big Tech / Cloud / Software | NVDA, MSFT, AAPL, GOOGL, AMZN, CRM, TSLA |
| Semiconductors | TSM, ASML, AVGO, AMD, MU, INTC, QCOM |
| Infrastructure | EQIX |

## 3. Dataset

- Period: 2018-01-02 to 2023-12-29
- 1,509 trading days
- 15 companies
- 22,635 ticker-date observations
- News coverage: 13,141 observations (58.1%)

The target variable is `target_vol_5d`, representing realized volatility over the next five trading days.

### Temporal configuration

- Lookback window: 10 trading days
- Forecast horizon: 5 trading days
- Chronological train/validation/test split: 70% / 15% / 15%
- StandardScaler fitted only on training data

## 4. Models and Features

### Features

**Price and market features:**
- Log returns and absolute returns
- Historical volatility (5, 10, and 20 days)
- Sector volatility
- VIX close and daily return

**News features:**
- Daily news count
- Aggregated FinBERT sentiment
- Neighbor sentiment

**Graph features:**
- Neighbor volatility
- Neighbor sentiment
- Company relationships: supplier, competitor, and partner

### Main model: CompactSTGAT

The main architecture consists of:

1. GRU — temporal feature extraction
2. GATConv — graph attention and neighbor aggregation
3. Residual connection
4. LayerNorm and Dropout
5. Linear prediction layer

The final model uses an ensemble of five independently trained models.

## 5. Installation & Setup

Clone the repository:

```bash
# HTTPS
git clone https://github.com/DamianBulu/FinGraph.git

# Or SSH
git clone git@github.com:DamianBulu/FinGraph.git
```

Navigate to the project directory:

```bash
cd FinGraph
```

Create and activate a virtual environment:

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Environment Variables (.env)

Environment variables are **optional**. The project can be installed and its main dashboard can be run without configuring all API keys.

If needed, create a `.env` file in the project root:

```env
# Optional: Hugging Face authentication
# Useful for downloading datasets from Hugging Face
HF_TOKEN=your_hf_token_here

# Optional: Online data access
# Used by additional online data collection functionality
FINNHUB_API_KEY=your_api_key_here
MARKETAUX_API_KEY=your_api_key_here

# Optional: Ollama configuration
# Used by additional online functionality
OLLAMA_HOST=http://localhost:11434
```

**Important:**
- `HF_TOKEN` is optional and may be useful when downloading datasets from Hugging Face.
- `FINNHUB_API_KEY` and `MARKETAUX_API_KEY` are optional and are intended for online data collection or additional online testing functionality.
- `OLLAMA_HOST` is optional and is only needed when using the corresponding Ollama functionality.
- These variables are not required for simply running the dashboard with the available project artifacts and results.

Never commit your real API keys or tokens to GitHub.

## 6. Quick Start

To launch the dashboard:

```bash
streamlit run app/dashboard.py
```

Open the following address in your browser:

```text
http://localhost:8501
```

The dashboard uses the available model artifacts and results stored in the `data/` directory.

## 7. Full Pipeline Execution

The following commands reproduce the data preparation and model training workflow.

### Step 1 — Download price data

```bash
python -m src.data_pipeline.fetch_prices
```

### Step 2 — Build the company graph

```bash
python -m src.data_pipeline.build_graph
```

### Step 3 — Process financial news

For local FNSPID data:

```bash
python -m src.data_pipeline.process_local_news
```

This requires the local dataset:

```text
data/nasdaq_exteral_data.csv
```

Alternatively, use the Hugging Face streaming pipeline:

```bash
python -m src.data_pipeline.fetch_news
```

### Step 4 — Build the dataset

```bash
python -m src.features.build_dataset
```

### Step 5 — Test the NLP pipeline

```bash
python -m src.nlp.test_nlp_pipeline
```

### Step 6 — Prepare the GNN dataset

```bash
python -m src.ml.dataset_gnn
```

### Step 7 — Train the models

```bash
# Traditional ML baselines
python -m src.ml.baselines

# Initial GNN model
python -m src.ml.train_gnn

# Improved models and ensemble
python -m src.ml.train_improved

# CompactSTGAT ensemble
python -m src.ml.train_gat
```

## 8. Project Structure

```text
FinGraph/
├── app/
│   └── dashboard.py
├── data/
│   ├── gat_artifacts_price_only.pt
│   ├── baselines_results.csv
│   ├── gat_results.csv
│   ├── gnn_results.csv
│   ├── improved_results.csv
│   ├── edges.csv
│   └── sample_daily_sentiment.csv
├── docs/
│   ├── dashboard.png
│   ├── predictions.png
│   └── model_comparison.png
├── src/
│   ├── config.py
│   ├── data_pipeline/
│   │   ├── fetch_prices.py
│   │   ├── fetch_news.py
│   │   ├── process_local_news.py
│   │   └── build_graph.py
│   ├── features/
│   │   └── build_dataset.py
│   ├── nlp/
│   │   ├── deduplicator.py
│   │   ├── sentiment.py
│   │   └── test_nlp_pipeline.py
│   └── ml/
│       ├── dataset_gnn.py
│       ├── baselines.py
│       ├── train_gnn.py
│       ├── train_improved.py
│       └── train_gat.py
├── .env
├── .gitignore
├── requirements.txt
└── README.md
```

## 9. Experimental Results

Test set: 2023.

| Model | Test RMSE | Test MAE | Test R² | Spearman |
|---|---:|---:|---:|---:|
| XGBoost HAR + VIX + Graph | **0.009701** | 0.007115 | **0.0972** | — |
| Ridge HAR + VIX + Graph | 0.009739 | 0.007173 | 0.0903 | — |
| GAT Compact Ens5 PriceVIX | 0.009793 | **0.007066** | 0.0800 | **0.3874** |
| GCN Compact Ens5 PriceVIX | 0.009850 | 0.007263 | 0.0692 | — |
| GCN Compact Ens5 All | 0.010093 | 0.007499 | 0.0229 | — |
| GAT Compact Ens5 All | 0.010437 | 0.008147 | -0.0450 | 0.2555 |

### Key observations

- XGBoost achieved the lowest test RMSE.
- GAT achieved the lowest test MAE and the strongest Spearman correlation among the evaluated models.
- Adding news sentiment did not improve GAT/GCN performance in these experiments.
- GAT attention weights provide insights into the influence of neighboring companies.

## 10. Risk Score

The dashboard maps predicted volatility to a 0–100 Risk Score using the 5th and 95th percentiles of the test predictions.

| Risk Score | Risk Level |
|---|---|
| Below 35 | Low |
| 35–69 | Medium |
| 70 or above | High |

## 11. Technologies

- Python
- PyTorch
- PyTorch Geometric
- Scikit-learn
- XGBoost
- FinBERT
- Hugging Face
- Streamlit
- PyVis
- Plotly
- yfinance

## 12. Notes

- The dashboard can be launched using the precomputed artifacts included in the repository.
- Reproducing the complete pipeline may require downloading the relevant financial and news datasets.
- Some online data collection and testing functionality requires optional API credentials.
- Model performance is based on the historical test period and does not guarantee future results.
