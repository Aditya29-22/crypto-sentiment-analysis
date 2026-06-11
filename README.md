# 🚀 Crypto Market Sentiment & Trader Performance Analysis

### Primetrade.ai — Data Science Assessment

[![Live Report](https://img.shields.io/badge/📊_Live_Report-View_Analysis-gold?style=for-the-badge&logo=jupyter)](https://aditya29-22.github.io/crypto-sentiment-analysis/)
[![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](Crypto_Sentiment_Trader_Analysis.ipynb)
[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)

---

## 📋 Overview

This project explores the **relationship between Bitcoin market sentiment (Fear/Greed Index) and historical Hyperliquid trader performance** to uncover hidden patterns and deliver actionable trading strategy insights.

**🔗 [View the Full Interactive Report →](https://aditya29-22.github.io/crypto-sentiment-analysis/)**

---

## 📊 Datasets

| Dataset | Records | Source |
|---------|---------|--------|
| **Historical Trader Data** (Hyperliquid) | 211,224 trades | [Download](https://drive.google.com/file/d/1IAfLZwu6rJzyWKgBToqwSmmVYU6VbjVs/view?usp=sharing) |
| **Bitcoin Fear & Greed Index** | 2,644 days | [Download](https://drive.google.com/file/d/1PgQC0tO8XN-wqkNyghWc_-mnrYv_nhSf/view?usp=sharing) |

**Trader Data Columns:** Account, Coin, Execution Price, Size USD, Size Tokens, Side, Direction, Timestamp, Start Position, Closed PnL, Fee, Trade ID, etc.

**Sentiment Data Columns:** Date, Value (0–100), Classification (Extreme Fear → Extreme Greed)

---

## 🔬 Analysis Framework

| # | Section | Description |
|---|---------|-------------|
| 1 | **Data Loading & Preprocessing** | Cleaning, feature engineering, dataset merging |
| 2 | **Executive Summary Dashboard** | Sentiment distribution, PnL, win rates, trade sizing |
| 3 | **PnL Deep Dive** | Violin plots, cumulative PnL, hour × sentiment heatmap |
| 4 | **Trader Behavior Analysis** | Long/Short ratios, frequency distribution, fee impact |
| 5 | **Top vs Bottom Trader Segmentation** | Top 10 vs Bottom 10 across 6 behavioral metrics |
| 6 | **Statistical Hypothesis Testing** | Kruskal-Wallis, Mann-Whitney U, Spearman ρ, Cohen's d |
| 7 | **Temporal Analysis** | Activity heatmaps, regime duration, sentiment transitions |
| 8 | **Coin-Level Performance** | Per-asset sentiment sensitivity (246 coins) |
| 9 | **Predictive Modeling** | Random Forest & Gradient Boosting classifiers |
| 10 | **Trader Clustering** | K-Means archetype discovery with PCA visualization |
| 11 | **Actionable Strategy Insights** | Contrarian vs Momentum backtest, optimal timing |

---

## 🏆 Key Findings

| # | Finding | Evidence |
|---|---------|----------|
| 1 | **Sentiment significantly impacts PnL distributions** | Kruskal-Wallis H=1227, p=2.24e-264 |
| 2 | **Win rates increase with sentiment** | 37.1% (Extreme Fear) → 46.5% (Extreme Greed) |
| 3 | **Extreme Greed yields highest avg PnL** | $67.89 avg per trade |
| 4 | **Fear is the only negative-avg-PnL regime** | -$13.39 avg PnL during Fear |
| 5 | **ML models achieve ~92% accuracy** | Random Forest: 91.8%, Gradient Boosting: 90.8% |
| 6 | **6 distinct trader archetypes identified** | Via K-Means clustering with PCA |
| 7 | **Sentiment has weak but significant correlation** | Spearman ρ = 0.038, p = 8.16e-69 |

---

## 📈 Visualizations

The analysis produces **10 professional dark-themed visualizations**:

<p align="center">
<img src="plots_professional/01_executive_dashboard.png" width="48%" />
<img src="plots_professional/05_statistical_analysis.png" width="48%" />
</p>
<p align="center">
<img src="plots_professional/09_trader_clustering.png" width="48%" />
<img src="plots_professional/10_strategy_insights.png" width="48%" />
</p>

---

## 🚀 Quick Start

### Prerequisites
```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn nbformat
```

### Run the Analysis
```bash
# Download datasets from links above and place in project root
# Then run the full analysis:
python crypto_sentiment_deep_analysis.py

# Or open the Jupyter notebook:
jupyter notebook Crypto_Sentiment_Trader_Analysis.ipynb
```

### Generate the Notebook
```bash
python generate_notebook.py
```

---

## 📁 Project Structure

```
crypto-sentiment-analysis/
├── Crypto_Sentiment_Trader_Analysis.ipynb  # 📓 Main notebook (submit this)
├── crypto_sentiment_deep_analysis.py       # 🔧 Full analysis script
├── generate_notebook.py                    # 🏗️ Notebook generator
├── index.html                              # 🌐 Deployed HTML report
├── plots_professional/                     # 📊 All 10 visualization PNGs
│   ├── 01_executive_dashboard.png
│   ├── 02_pnl_deep_dive.png
│   ├── 03_trader_behavior.png
│   ├── 04_top_vs_bottom_traders.png
│   ├── 05_statistical_analysis.png
│   ├── 06_temporal_analysis.png
│   ├── 07_coin_analysis.png
│   ├── 08_predictive_modeling.png
│   ├── 09_trader_clustering.png
│   └── 10_strategy_insights.png
└── README.md
```

---

## 💡 Strategic Recommendations

1. **Use Fear/Greed Index as a position sizing signal** — Scale positions with sentiment confidence
2. **Increase positions during sentiment transitions** — Regime changes offer highest alpha
3. **Study top trader behavior in Greed phases** — They maintain higher win rates AND larger sizes
4. **Implement stop-losses during Extreme Fear** — Highest max drawdown regime
5. **Monitor HYPE token sentiment sensitivity** — Shows outsized sentiment correlation
6. **Combine sentiment with technical indicators** — Sentiment alone explains ~4% of variance
7. **Contrarian "Buy Fear" strategy shows promise** — $88 avg PnL vs -$8 for selling fear

---

## 🛠️ Tech Stack

- **Data Processing:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn (custom dark theme)
- **Statistics:** SciPy (Kruskal-Wallis, Mann-Whitney U, Spearman)
- **Machine Learning:** Scikit-learn (Random Forest, Gradient Boosting, K-Means, PCA)
- **Notebook:** Jupyter, nbformat

---

<p align="center">
<b>Built for Primetrade.ai Data Science Assessment</b><br>
<i>Exploring the intersection of market psychology and trading performance</i>
</p>
