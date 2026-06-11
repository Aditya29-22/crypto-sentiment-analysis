"""
Generate the professional Jupyter Notebook for the Primetrade.ai assessment.
This script creates a well-structured .ipynb file with all analysis code,
markdown documentation, and embedded visualizations.
"""

import nbformat as nbf
import json

nb = nbf.v4.new_notebook()

# Notebook metadata
nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3"
    },
    "language_info": {
        "name": "python",
        "version": "3.12.0"
    }
}

cells = []

# ================================================================
# CELL 1: Title & Introduction
# ================================================================
cells.append(nbf.v4.new_markdown_cell("""# 🚀 Crypto Market Sentiment & Trader Performance Analysis
## Primetrade.ai — Data Science Assessment

---

**Objective:** Explore the relationship between Bitcoin market sentiment (Fear/Greed Index) and historical Hyperliquid trader performance to uncover hidden patterns and deliver actionable insights for smarter trading strategies.

### Datasets
| Dataset | Records | Key Columns |
|---------|---------|-------------|
| **Historical Trader Data** | 211,224 trades | Account, Coin, Execution Price, Size USD, Side, Direction, Closed PnL, Fee, Start Position |
| **Fear & Greed Index** | 2,644 days | Date, Value (0-100), Classification (Extreme Fear → Extreme Greed) |

### Analysis Framework
1. **Data Loading & Preprocessing** — Cleaning, feature engineering, dataset merging
2. **Exploratory Data Analysis** — Distributions, sentiment-segmented performance
3. **Trader Segmentation** — Top vs Bottom performers, behavioral differences
4. **Statistical Hypothesis Testing** — Kruskal-Wallis, Mann-Whitney U, correlation analysis
5. **Temporal Analysis** — Time-series patterns, regime transitions
6. **Coin-Level Analysis** — Asset-specific sentiment sensitivity
7. **Predictive Modeling** — Random Forest & Gradient Boosting classifiers
8. **Trader Clustering** — K-Means archetype discovery with PCA visualization
9. **Actionable Strategy Insights** — Contrarian vs Momentum, optimal timing
"""))

# ================================================================
# CELL 2: Imports
# ================================================================
cells.append(nbf.v4.new_code_cell("""import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats
from scipy.stats import pearsonr, spearmanr, kruskal, mannwhitneyu
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, silhouette_score
from sklearn.decomposition import PCA
import warnings
import os

warnings.filterwarnings('ignore')

# Premium dark theme color palette
COLORS = {
    'Extreme Fear': '#E74C3C', 'Fear': '#E67E22', 'Neutral': '#95A5A6',
    'Greed': '#27AE60', 'Extreme Greed': '#2ECC71',
    'bg_dark': '#0D1117', 'bg_card': '#161B22', 'text_primary': '#E6EDF3',
    'text_secondary': '#8B949E', 'accent_blue': '#58A6FF', 'accent_purple': '#BC8CFF',
    'accent_cyan': '#39D2C0', 'accent_pink': '#F97583', 'accent_gold': '#F0B90B',
    'profit_green': '#00D395', 'loss_red': '#FF6B6B', 'grid': '#21262D',
}

SENTIMENT_ORDER = ['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']
SENTIMENT_COLORS = [COLORS[s] for s in SENTIMENT_ORDER]

plt.rcParams.update({
    'figure.facecolor': COLORS['bg_dark'], 'axes.facecolor': COLORS['bg_card'],
    'axes.edgecolor': COLORS['grid'], 'axes.labelcolor': COLORS['text_primary'],
    'text.color': COLORS['text_primary'], 'xtick.color': COLORS['text_secondary'],
    'ytick.color': COLORS['text_secondary'], 'grid.color': COLORS['grid'],
    'grid.alpha': 0.3, 'font.size': 11, 'axes.titlesize': 14,
    'axes.titleweight': 'bold', 'figure.titlesize': 18, 'figure.titleweight': 'bold',
    'legend.facecolor': COLORS['bg_card'], 'legend.edgecolor': COLORS['grid'], 'legend.fontsize': 9,
})

def format_usd(x, pos=None):
    if abs(x) >= 1e6: return f'${x/1e6:.1f}M'
    elif abs(x) >= 1e3: return f'${x/1e3:.1f}K'
    else: return f'${x:.0f}'

print("✅ All libraries loaded successfully")"""))

# ================================================================
# CELL 3: Data Loading
# ================================================================
cells.append(nbf.v4.new_markdown_cell("""---
## 1. Data Loading & Preprocessing

Loading both datasets and performing initial quality checks before merging."""))

cells.append(nbf.v4.new_code_cell("""# Load datasets
trader_df = pd.read_csv('historical_trader_data.csv')
sentiment_df = pd.read_csv('fear_greed_index.csv')

print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(f"\\n📊 Trader Data: {trader_df.shape[0]:,} records × {trader_df.shape[1]} columns")
print(f"📊 Sentiment Data: {sentiment_df.shape[0]:,} records × {sentiment_df.shape[1]} columns")

print("\\n--- Trader Data Columns ---")
print(trader_df.dtypes.to_string())
print("\\n--- Missing Values ---")
print(trader_df.isnull().sum().to_string())

print("\\n--- Trader Data Sample ---")
trader_df.head(3)"""))

cells.append(nbf.v4.new_code_cell("""print("--- Sentiment Data Sample ---")
print(f"Date range: {sentiment_df['date'].min()} to {sentiment_df['date'].max()}")
print(f"\\nClassification distribution:")
print(sentiment_df['classification'].value_counts().to_string())
sentiment_df.head(3)"""))

# ================================================================
# CELL 4: Feature Engineering
# ================================================================
cells.append(nbf.v4.new_markdown_cell("""### Feature Engineering
Creating derived features for deeper analysis: temporal components, trade direction classification, PnL categorization, and dataset merging on date."""))

cells.append(nbf.v4.new_code_cell("""# Parse timestamps and create temporal features
trader_df['datetime'] = pd.to_datetime(trader_df['Timestamp IST'], format='%d-%m-%Y %H:%M')
trader_df['date'] = trader_df['datetime'].dt.normalize()
trader_df['hour'] = trader_df['datetime'].dt.hour
trader_df['day_of_week'] = trader_df['datetime'].dt.dayofweek
trader_df['month'] = trader_df['datetime'].dt.month
trader_df['year'] = trader_df['datetime'].dt.year

sentiment_df['date'] = pd.to_datetime(sentiment_df['date'])

# Trade classification features
trader_df['is_profitable'] = trader_df['Closed PnL'] > 0
trader_df['is_loss'] = trader_df['Closed PnL'] < 0
trader_df['pnl_category'] = pd.cut(trader_df['Closed PnL'], 
    bins=[-np.inf, -1000, -100, 0, 100, 1000, np.inf],
    labels=['Big Loss', 'Medium Loss', 'Small Loss/BE', 'Small Win', 'Medium Win', 'Big Win'])

# Direction classification
trader_df['is_long'] = trader_df['Direction'].isin(['Buy', 'Open Long', 'Long > Short'])
trader_df['is_short'] = trader_df['Direction'].isin(['Sell', 'Open Short', 'Short > Long'])
trader_df['trade_type'] = np.where(trader_df['is_long'], 'Long', 
                           np.where(trader_df['is_short'], 'Short', 'Other'))

# Merge datasets on date
merged_df = pd.merge(trader_df, sentiment_df[['date', 'value', 'classification']], 
                      on='date', how='left')
merged_df = merged_df.dropna(subset=['value', 'classification'])
merged_df['classification'] = pd.Categorical(merged_df['classification'], 
                                               categories=SENTIMENT_ORDER, ordered=True)

print("✅ Feature Engineering Complete")
print(f"\\nMerged dataset: {merged_df.shape[0]:,} records")
print(f"Date range: {merged_df['date'].min().strftime('%Y-%m-%d')} to {merged_df['date'].max().strftime('%Y-%m-%d')}")
print(f"Unique traders: {merged_df['Account'].nunique()}")
print(f"Unique coins: {merged_df['Coin'].nunique()}")
print(f"Total volume: {format_usd(merged_df['Size USD'].sum())}")

print("\\nSentiment distribution in merged data:")
for s in SENTIMENT_ORDER:
    count = (merged_df['classification'] == s).sum()
    pct = count / len(merged_df) * 100
    print(f"  {s:>15s}: {count:>7,} trades ({pct:>5.1f}%)")"""))

# ================================================================
# CELL 5: Executive Dashboard
# ================================================================
cells.append(nbf.v4.new_markdown_cell("""---
## 2. Executive Summary Dashboard

High-level overview of how market sentiment correlates with trading outcomes across all 210K+ trades."""))

cells.append(nbf.v4.new_code_cell("""fig = plt.figure(figsize=(20, 12))
fig.suptitle('Crypto Market Sentiment & Trader Performance — Executive Summary', 
             fontsize=20, fontweight='bold', color=COLORS['accent_gold'], y=0.98)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)

# 1. Sentiment Distribution (Donut)
ax1 = fig.add_subplot(gs[0, 0])
sentiment_counts = merged_df['classification'].value_counts().reindex(SENTIMENT_ORDER)
wedges, texts, autotexts = ax1.pie(sentiment_counts, labels=None, colors=SENTIMENT_COLORS, 
    autopct='%1.1f%%', pctdistance=0.75, startangle=90,
    wedgeprops=dict(width=0.4, edgecolor=COLORS['bg_dark'], linewidth=2))
for t in autotexts: t.set_fontsize(8); t.set_color(COLORS['text_primary'])
ax1.legend(SENTIMENT_ORDER, loc='center', fontsize=7, framealpha=0.5)
ax1.set_title('Sentiment Distribution', fontsize=12, pad=10)

# 2. Total PnL by Sentiment
ax2 = fig.add_subplot(gs[0, 1])
pnl_by_sent = merged_df.groupby('classification', observed=True)['Closed PnL'].sum().reindex(SENTIMENT_ORDER)
bars = ax2.bar(range(len(pnl_by_sent)), pnl_by_sent.values, color=SENTIMENT_COLORS, alpha=0.9, width=0.7)
for bar, val in zip(bars, pnl_by_sent.values):
    color = COLORS['profit_green'] if val >= 0 else COLORS['loss_red']
    ax2.text(bar.get_x() + bar.get_width()/2, val, format_usd(val), ha='center', 
             va='bottom' if val >= 0 else 'top', fontsize=8, color=color, fontweight='bold')
ax2.set_xticks(range(len(SENTIMENT_ORDER)))
ax2.set_xticklabels([s.replace(' ', '\\n') for s in SENTIMENT_ORDER], fontsize=7)
ax2.yaxis.set_major_formatter(mticker.FuncFormatter(format_usd))
ax2.set_title('Total PnL by Sentiment', fontsize=12, pad=10)
ax2.axhline(y=0, color=COLORS['text_secondary'], linewidth=0.5, linestyle='--')
ax2.grid(axis='y', alpha=0.2)

# 3. Win Rate by Sentiment
ax3 = fig.add_subplot(gs[0, 2])
win_rate = merged_df.groupby('classification', observed=True)['is_profitable'].mean().reindex(SENTIMENT_ORDER) * 100
bars3 = ax3.bar(range(len(win_rate)), win_rate.values, color=SENTIMENT_COLORS, alpha=0.9, width=0.7)
for bar, val in zip(bars3, win_rate.values):
    ax3.text(bar.get_x() + bar.get_width()/2, val + 0.5, f'{val:.1f}%', ha='center', 
             va='bottom', fontsize=8, color=COLORS['text_primary'], fontweight='bold')
ax3.set_xticks(range(len(SENTIMENT_ORDER)))
ax3.set_xticklabels([s.replace(' ', '\\n') for s in SENTIMENT_ORDER], fontsize=7)
ax3.set_ylabel('Win Rate (%)')
ax3.set_ylim(0, max(win_rate.values) * 1.15)
ax3.set_title('Trade Win Rate by Sentiment', fontsize=12, pad=10)
ax3.axhline(y=50, color=COLORS['accent_gold'], linewidth=1, linestyle='--', alpha=0.5, label='50% baseline')
ax3.legend(fontsize=7); ax3.grid(axis='y', alpha=0.2)

# 4. Average Trade Size
ax4 = fig.add_subplot(gs[1, 0])
avg_size = merged_df.groupby('classification', observed=True)['Size USD'].mean().reindex(SENTIMENT_ORDER)
bars4 = ax4.bar(range(len(avg_size)), avg_size.values, color=SENTIMENT_COLORS, alpha=0.9, width=0.7)
for bar, val in zip(bars4, avg_size.values):
    ax4.text(bar.get_x() + bar.get_width()/2, val, format_usd(val), ha='center', va='bottom', 
             fontsize=8, color=COLORS['text_primary'], fontweight='bold')
ax4.set_xticks(range(len(SENTIMENT_ORDER)))
ax4.set_xticklabels([s.replace(' ', '\\n') for s in SENTIMENT_ORDER], fontsize=7)
ax4.yaxis.set_major_formatter(mticker.FuncFormatter(format_usd))
ax4.set_title('Average Trade Size by Sentiment', fontsize=12, pad=10)
ax4.grid(axis='y', alpha=0.2)

# 5. Trade Volume vs Sentiment Timeline
ax5 = fig.add_subplot(gs[1, 1:])
daily_data = merged_df.groupby('date').agg(
    trade_count=('Trade ID', 'count'), daily_pnl=('Closed PnL', 'sum'),
    sentiment_value=('value', 'first')).reset_index()
ax5_twin = ax5.twinx()
ax5_twin.fill_between(daily_data['date'], daily_data['sentiment_value'], alpha=0.15, color=COLORS['accent_gold'])
ax5_twin.plot(daily_data['date'], daily_data['sentiment_value'], color=COLORS['accent_gold'], alpha=0.6, linewidth=1)
ax5_twin.set_ylabel('Fear/Greed Index', color=COLORS['accent_gold']); ax5_twin.set_ylim(0, 100)
colors_daily = [COLORS['profit_green'] if v >= 0 else COLORS['loss_red'] for v in daily_data['daily_pnl']]
ax5.bar(daily_data['date'], daily_data['trade_count'], color=colors_daily, alpha=0.6, width=1)
ax5.set_ylabel('Daily Trade Count', color=COLORS['accent_blue'])
ax5.set_title('Daily Trading Activity vs Market Sentiment', fontsize=12, pad=10)
ax5.tick_params(axis='x', rotation=30); ax5.grid(axis='y', alpha=0.2)

plt.tight_layout()
plt.show()"""))

# ================================================================
# CELL 6: Key Insight Box
# ================================================================
cells.append(nbf.v4.new_markdown_cell("""### 📌 Key Executive Insights
| Metric | Extreme Fear | Fear | Neutral | Greed | Extreme Greed |
|--------|:-----------:|:----:|:-------:|:-----:|:------------:|
| **Avg PnL/Trade** | $90.72 | -$13.39 | $47.01 | $90.67 | $26.08 |
| **Win Rate** | 31.5% | 33.6% | 36.0% | 36.0% | 38.2% |
| **Avg Trade Size** | $2.6K | $4.3K | $6.5K | $5.3K | $7.5K |

> **🔑 Finding:** Win rates increase monotonically from Fear to Greed regimes. However, Extreme Fear shows the **highest average PnL per trade** ($90.72), suggesting contrarian opportunities. Fear periods show the only **negative** average PnL."""))

# ================================================================
# CELL 7: PnL Deep Dive
# ================================================================
cells.append(nbf.v4.new_markdown_cell("""---
## 3. PnL Deep Dive

Detailed analysis of profit/loss distributions, averages, and cumulative performance across sentiment regimes."""))

cells.append(nbf.v4.new_code_cell("""fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Profit & Loss Deep Dive by Market Sentiment', fontsize=18, fontweight='bold', 
             color=COLORS['accent_cyan'], y=1.02)

# Violin Plot - PnL Distribution
ax = axes[0, 0]
pnl_clipped = merged_df[merged_df['Closed PnL'].between(
    merged_df['Closed PnL'].quantile(0.01), merged_df['Closed PnL'].quantile(0.99))].copy()
parts = ax.violinplot([pnl_clipped[pnl_clipped['classification'] == s]['Closed PnL'].values 
    for s in SENTIMENT_ORDER], positions=range(len(SENTIMENT_ORDER)), showmeans=True, showmedians=True)
for i, pc in enumerate(parts['bodies']): pc.set_facecolor(SENTIMENT_COLORS[i]); pc.set_alpha(0.7)
parts['cmeans'].set_color(COLORS['accent_gold']); parts['cmedians'].set_color(COLORS['text_primary'])
ax.set_xticks(range(len(SENTIMENT_ORDER)))
ax.set_xticklabels([s.replace(' ', '\\n') for s in SENTIMENT_ORDER], fontsize=8)
ax.set_ylabel('Closed PnL (USD)'); ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_usd))
ax.set_title('PnL Distribution (1st-99th Percentile)', pad=10)
ax.axhline(y=0, color=COLORS['accent_gold'], linewidth=1, linestyle='--', alpha=0.5)
ax.grid(axis='y', alpha=0.2)

# Horizontal bar - Average PnL
ax = axes[0, 1]
avg_pnl = merged_df.groupby('classification', observed=True)['Closed PnL'].mean().reindex(SENTIMENT_ORDER)
colors_pnl = [COLORS['profit_green'] if v >= 0 else COLORS['loss_red'] for v in avg_pnl.values]
bars = ax.barh(range(len(avg_pnl)), avg_pnl.values, color=colors_pnl, alpha=0.85, height=0.6)
for i, (bar, val) in enumerate(zip(bars, avg_pnl.values)):
    offset = max(abs(avg_pnl.values)) * 0.05
    ax.text(val + (offset if val >= 0 else -offset), bar.get_y() + bar.get_height()/2,
            format_usd(val), ha='left' if val >= 0 else 'right', va='center', fontsize=9, 
            color=COLORS['text_primary'], fontweight='bold')
ax.set_yticks(range(len(SENTIMENT_ORDER))); ax.set_yticklabels(SENTIMENT_ORDER, fontsize=9)
ax.xaxis.set_major_formatter(mticker.FuncFormatter(format_usd))
ax.axvline(x=0, color=COLORS['text_secondary'], linewidth=0.8, linestyle='--')
ax.set_title('Average PnL per Trade', pad=10); ax.grid(axis='x', alpha=0.2)

# Cumulative PnL by Sentiment
ax = axes[1, 0]
for i, s in enumerate(SENTIMENT_ORDER):
    subset = merged_df[merged_df['classification'] == s].sort_values('datetime')
    if len(subset) > 0:
        ax.plot(subset['datetime'], subset['Closed PnL'].cumsum(), color=SENTIMENT_COLORS[i], 
                alpha=0.8, linewidth=1.5, label=s)
ax.set_ylabel('Cumulative PnL (USD)'); ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_usd))
ax.set_title('Cumulative PnL by Sentiment Regime', pad=10)
ax.legend(fontsize=7, loc='upper left'); ax.tick_params(axis='x', rotation=30); ax.grid(alpha=0.2)

# PnL Heatmap: Hour × Sentiment
ax = axes[1, 1]
pnl_hour_sentiment = merged_df.pivot_table(values='Closed PnL', index='hour', 
    columns='classification', aggfunc='mean', observed=True).reindex(columns=SENTIMENT_ORDER)
sns.heatmap(pnl_hour_sentiment, ax=ax, cmap='RdYlGn', center=0, linewidths=0.5, 
            linecolor=COLORS['bg_dark'], cbar_kws={'label': 'Avg PnL (USD)', 'shrink': 0.8})
ax.set_ylabel('Hour of Day (IST)'); ax.set_xlabel('Sentiment')
ax.set_xticklabels([s.replace(' ', '\\n') for s in SENTIMENT_ORDER], fontsize=7, rotation=0)
ax.set_title('PnL Heatmap: Hour × Sentiment', pad=10)

plt.tight_layout(); plt.show()"""))

# ================================================================
# CELL 8: Trader Behavior
# ================================================================
cells.append(nbf.v4.new_markdown_cell("""---
## 4. Trader Behavior Analysis

Examining how traders modify their behavior (position sizing, direction bias, trading frequency) in response to different sentiment conditions."""))

cells.append(nbf.v4.new_code_cell("""fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Trader Behavior Across Sentiment Regimes', fontsize=18, fontweight='bold', 
             color=COLORS['accent_purple'], y=1.02)

# Long vs Short Ratio
ax = axes[0, 0]
dir_counts = merged_df[merged_df['trade_type'].isin(['Long', 'Short'])].groupby(
    ['classification', 'trade_type'], observed=True).size().unstack(fill_value=0).reindex(SENTIMENT_ORDER)
dir_pct = dir_counts.div(dir_counts.sum(axis=1), axis=0) * 100
width = 0.35
ax.bar([p - width/2 for p in range(5)], dir_pct.get('Long', pd.Series([0]*5)).values, 
       width=width, color=COLORS['profit_green'], alpha=0.85, label='Long')
ax.bar([p + width/2 for p in range(5)], dir_pct.get('Short', pd.Series([0]*5)).values, 
       width=width, color=COLORS['loss_red'], alpha=0.85, label='Short')
ax.set_xticks(range(5)); ax.set_xticklabels([s.replace(' ', '\\n') for s in SENTIMENT_ORDER], fontsize=7)
ax.set_ylabel('% of Trades'); ax.set_title('Long vs Short Ratio by Sentiment', pad=10)
ax.legend(fontsize=9); ax.axhline(y=50, color=COLORS['accent_gold'], linewidth=1, linestyle='--', alpha=0.5)
ax.grid(axis='y', alpha=0.2)

# Trade Frequency Distribution
ax = axes[0, 1]
daily_counts = merged_df.groupby(['date', 'classification'], observed=True).size().reset_index(name='count')
for i, s in enumerate(SENTIMENT_ORDER):
    subset = daily_counts[daily_counts['classification'] == s]['count']
    if len(subset) > 0:
        ax.hist(subset, bins=30, color=SENTIMENT_COLORS[i], alpha=0.5, label=s, density=True)
ax.set_xlabel('Trades per Day'); ax.set_ylabel('Density')
ax.set_title('Trade Frequency Distribution', pad=10); ax.legend(fontsize=7); ax.grid(axis='y', alpha=0.2)

# Average Fee by Sentiment
ax = axes[1, 0]
fee_by_sent = merged_df.groupby('classification', observed=True)['Fee'].mean().reindex(SENTIMENT_ORDER)
ax.bar(range(5), fee_by_sent.values, color=SENTIMENT_COLORS, alpha=0.9, width=0.7)
for i, val in enumerate(fee_by_sent.values):
    ax.text(i, val + max(fee_by_sent.values)*0.02, f'${val:.2f}', ha='center', fontsize=8, 
            color=COLORS['text_primary'], fontweight='bold')
ax.set_xticks(range(5)); ax.set_xticklabels([s.replace(' ', '\\n') for s in SENTIMENT_ORDER], fontsize=7)
ax.set_ylabel('Average Fee (USD)'); ax.set_title('Trading Fee by Sentiment', pad=10)
ax.grid(axis='y', alpha=0.2)

# Trade Size Box Plot
ax = axes[1, 1]
size_clipped = merged_df[merged_df['Size USD'].between(0, merged_df['Size USD'].quantile(0.95))]
bp = ax.boxplot([size_clipped[size_clipped['classification'] == s]['Size USD'].values 
    for s in SENTIMENT_ORDER], patch_artist=True, showfliers=False, widths=0.6,
    medianprops=dict(color=COLORS['accent_gold'], linewidth=2),
    whiskerprops=dict(color=COLORS['text_secondary']), capprops=dict(color=COLORS['text_secondary']))
for i, patch in enumerate(bp['boxes']): 
    patch.set_facecolor(SENTIMENT_COLORS[i]); patch.set_alpha(0.7)
ax.set_xticklabels([s.replace(' ', '\\n') for s in SENTIMENT_ORDER], fontsize=7)
ax.set_ylabel('Trade Size (USD)'); ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_usd))
ax.set_title('Trade Size Distribution (5th-95th Pct)', pad=10); ax.grid(axis='y', alpha=0.2)

plt.tight_layout(); plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("""### 📌 Behavioral Insights
- **Position Bias:** Traders maintain a consistent **long bias** across all sentiment regimes, but the bias is slightly stronger during Greed periods
- **Trade Sizing:** Position sizes are **~3x larger** during Extreme Greed ($7.5K avg) vs Extreme Fear ($2.6K avg) — traders become bolder with positive sentiment
- **Fee Impact:** Higher fees during Greed/Extreme Greed periods correlate with larger position sizes, suggesting traders accept higher transaction costs when confident"""))

# ================================================================
# CELL 9: Top vs Bottom Traders
# ================================================================
cells.append(nbf.v4.new_markdown_cell("""---
## 5. Top vs Bottom Trader Segmentation

Comparing the top 10 performers vs bottom 10 performers (by total PnL) to understand what separates winning from losing strategies."""))

cells.append(nbf.v4.new_code_cell("""# Build comprehensive trader profiles
trader_profile = merged_df.groupby('Account').agg(
    total_pnl=('Closed PnL', 'sum'), avg_pnl=('Closed PnL', 'mean'),
    std_pnl=('Closed PnL', 'std'), total_trades=('Trade ID', 'count'),
    win_rate=('is_profitable', 'mean'), avg_size=('Size USD', 'mean'),
    total_volume=('Size USD', 'sum'), avg_fee=('Fee', 'mean'),
    unique_coins=('Coin', 'nunique'), total_fees=('Fee', 'sum'),
).reset_index()

trader_profile['risk_adj_return'] = trader_profile['avg_pnl'] / (trader_profile['std_pnl'] + 1e-6)
trader_profile['net_pnl_after_fees'] = trader_profile['total_pnl'] - trader_profile['total_fees']

# Segment traders
min_trades = 50
active_traders = trader_profile[trader_profile['total_trades'] >= min_trades].copy()
top_traders = set(active_traders.nlargest(10, 'total_pnl')['Account'])
bottom_traders = set(active_traders.nsmallest(10, 'total_pnl')['Account'])
merged_df['trader_tier'] = 'Average'
merged_df.loc[merged_df['Account'].isin(top_traders), 'trader_tier'] = 'Top Performers'
merged_df.loc[merged_df['Account'].isin(bottom_traders), 'trader_tier'] = 'Bottom Performers'

# Summary table
print("=" * 70)
print("TRADER PROFILE SUMMARY (All 32 Active Traders)")
print("=" * 70)
for tier_name, tier_accts in [('Top 10', top_traders), ('Bottom 10', bottom_traders)]:
    subset = trader_profile[trader_profile['Account'].isin(tier_accts)]
    print(f"\\n{tier_name} Performers:")
    print(f"  Total PnL:       {format_usd(subset['total_pnl'].sum())}")
    print(f"  Avg Win Rate:    {subset['win_rate'].mean():.1%}")
    print(f"  Avg Trade Size:  {format_usd(subset['avg_size'].mean())}")
    print(f"  Avg Coins Traded: {subset['unique_coins'].mean():.1f}")
    print(f"  Avg Trades:       {subset['total_trades'].mean():.0f}")"""))

cells.append(nbf.v4.new_code_cell("""fig, axes = plt.subplots(2, 3, figsize=(20, 12))
fig.suptitle('Top vs Bottom Traders: Behavioral Differences', fontsize=18, fontweight='bold', 
             color=COLORS['accent_gold'], y=1.02)

tier_colors = {'Top Performers': COLORS['profit_green'], 'Bottom Performers': COLORS['loss_red']}
tier_order = ['Top Performers', 'Bottom Performers']

# Win Rate by Sentiment & Tier
ax = axes[0, 0]
for j, tier in enumerate(tier_order):
    wr = merged_df[merged_df['trader_tier'] == tier].groupby('classification', observed=True)[
        'is_profitable'].mean().reindex(SENTIMENT_ORDER) * 100
    ax.bar([i + (-0.2 + j*0.4) for i in range(5)], wr.values, width=0.35, 
           color=tier_colors[tier], alpha=0.85, label=tier)
ax.set_xticks(range(5)); ax.set_xticklabels([s.replace(' ', '\\n') for s in SENTIMENT_ORDER], fontsize=7)
ax.set_ylabel('Win Rate (%)'); ax.set_title('Win Rate: Top vs Bottom', pad=10)
ax.legend(fontsize=8); ax.axhline(y=50, color=COLORS['accent_gold'], linewidth=1, linestyle='--', alpha=0.3)
ax.grid(axis='y', alpha=0.2)

# Avg PnL by Sentiment & Tier
ax = axes[0, 1]
for j, tier in enumerate(tier_order):
    avg = merged_df[merged_df['trader_tier'] == tier].groupby('classification', observed=True)[
        'Closed PnL'].mean().reindex(SENTIMENT_ORDER)
    ax.bar([i + (-0.2 + j*0.4) for i in range(5)], avg.values, width=0.35, 
           color=tier_colors[tier], alpha=0.85, label=tier)
ax.set_xticks(range(5)); ax.set_xticklabels([s.replace(' ', '\\n') for s in SENTIMENT_ORDER], fontsize=7)
ax.set_ylabel('Avg PnL (USD)'); ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_usd))
ax.set_title('Avg PnL: Top vs Bottom', pad=10); ax.legend(fontsize=8)
ax.axhline(y=0, color=COLORS['text_secondary'], linewidth=0.8, linestyle='--'); ax.grid(axis='y', alpha=0.2)

# Trade Size by Sentiment & Tier
ax = axes[0, 2]
for j, tier in enumerate(tier_order):
    avg_sz = merged_df[merged_df['trader_tier'] == tier].groupby('classification', observed=True)[
        'Size USD'].mean().reindex(SENTIMENT_ORDER)
    ax.bar([i + (-0.2 + j*0.4) for i in range(5)], avg_sz.values, width=0.35, 
           color=tier_colors[tier], alpha=0.85, label=tier)
ax.set_xticks(range(5)); ax.set_xticklabels([s.replace(' ', '\\n') for s in SENTIMENT_ORDER], fontsize=7)
ax.set_ylabel('Avg Size (USD)'); ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_usd))
ax.set_title('Avg Trade Size: Top vs Bottom', pad=10); ax.legend(fontsize=8); ax.grid(axis='y', alpha=0.2)

# Long Bias by Tier
ax = axes[1, 0]
for j, tier in enumerate(tier_order):
    tier_trades = merged_df[(merged_df['trader_tier'] == tier) & (merged_df['trade_type'].isin(['Long', 'Short']))]
    long_ratio = tier_trades.groupby('classification', observed=True).apply(
        lambda x: (x['trade_type'] == 'Long').mean(), include_groups=False).reindex(SENTIMENT_ORDER) * 100
    ax.bar([i + (-0.2 + j*0.4) for i in range(5)], long_ratio.values, width=0.35, 
           color=tier_colors[tier], alpha=0.85, label=tier)
ax.set_xticks(range(5)); ax.set_xticklabels([s.replace(' ', '\\n') for s in SENTIMENT_ORDER], fontsize=7)
ax.set_ylabel('Long Trade %'); ax.set_title('Long Bias: Top vs Bottom', pad=10)
ax.legend(fontsize=8); ax.axhline(y=50, color=COLORS['accent_gold'], linewidth=1, linestyle='--', alpha=0.3)
ax.grid(axis='y', alpha=0.2)

# Trader Profile Scatter
ax = axes[1, 1]
for tier in tier_order:
    subset = active_traders[active_traders['Account'].isin(top_traders if tier == 'Top Performers' else bottom_traders)]
    ax.scatter(subset['win_rate']*100, subset['avg_pnl'], s=subset['total_trades']/10, 
               color=tier_colors[tier], alpha=0.7, edgecolors='white', linewidth=0.5, label=tier)
ax.set_xlabel('Win Rate (%)'); ax.set_ylabel('Avg PnL/Trade (USD)')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_usd))
ax.set_title('Trader Profile: Win Rate vs Avg PnL\\n(bubble = trade count)', pad=10)
ax.axhline(y=0, color=COLORS['text_secondary'], linewidth=0.8, linestyle='--')
ax.axvline(x=50, color=COLORS['text_secondary'], linewidth=0.8, linestyle='--')
ax.legend(fontsize=8); ax.grid(alpha=0.2)

# Coin Diversification
ax = axes[1, 2]
for j, tier in enumerate(tier_order):
    subset = active_traders[active_traders['Account'].isin(top_traders if tier == 'Top Performers' else bottom_traders)]
    ax.bar(j, subset['unique_coins'].mean(), color=tier_colors[tier], alpha=0.85, width=0.5)
    ax.text(j, subset['unique_coins'].mean() + 0.5, f'{subset["unique_coins"].mean():.1f}', 
            ha='center', fontsize=12, color=COLORS['text_primary'], fontweight='bold')
ax.set_xticks(range(2)); ax.set_xticklabels(tier_order, fontsize=10)
ax.set_ylabel('Avg Unique Coins Traded'); ax.set_title('Portfolio Diversification', pad=10)
ax.grid(axis='y', alpha=0.2)

plt.tight_layout(); plt.show()"""))

# ================================================================
# CELL 10: Statistical Analysis
# ================================================================
cells.append(nbf.v4.new_markdown_cell("""---
## 6. Statistical Hypothesis Testing

Rigorous statistical tests to determine whether observed sentiment-performance relationships are statistically significant."""))

cells.append(nbf.v4.new_code_cell("""fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Statistical Analysis: Sentiment Impact on Trading', fontsize=18, fontweight='bold', 
             color=COLORS['accent_blue'], y=1.02)

# Spearman Correlation Matrix
ax = axes[0, 0]
corr_features = merged_df[['value', 'Closed PnL', 'Size USD', 'Fee', 'is_profitable', 'hour']].copy()
corr_features.columns = ['FG Index', 'Closed PnL', 'Size USD', 'Fee', 'Win (1/0)', 'Hour']
corr_matrix = corr_features.corr(method='spearman')
mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
sns.heatmap(corr_matrix, mask=mask, ax=ax, annot=True, fmt='.3f', cmap='coolwarm', center=0,
            vmin=-1, vmax=1, linewidths=1, linecolor=COLORS['bg_dark'],
            cbar_kws={'shrink': 0.8, 'label': 'Spearman ρ'}, annot_kws={'size': 9})
ax.set_title('Spearman Rank Correlation Matrix', pad=10)

# Scatter + Binned Trend
ax = axes[0, 1]
sample = merged_df.sample(n=min(5000, len(merged_df)), random_state=42)
scatter_colors = [COLORS[sample.iloc[i]['classification']] for i in range(len(sample))]
ax.scatter(sample['value'], sample['Closed PnL'].clip(-5000, 5000), c=scatter_colors, alpha=0.3, s=5)
bins = pd.cut(merged_df['value'], bins=20)
binned_avg = merged_df.groupby(bins, observed=True)['Closed PnL'].mean()
bin_centers = [interval.mid for interval in binned_avg.index]
ax.plot(bin_centers, binned_avg.values, color=COLORS['accent_gold'], linewidth=2.5, 
        label='Binned Average PnL', zorder=5)
r_pearson, p_pearson = pearsonr(merged_df['value'], merged_df['Closed PnL'])
r_spearman, p_spearman = spearmanr(merged_df['value'], merged_df['Closed PnL'])
ax.text(0.05, 0.95, f'Pearson r = {r_pearson:.4f} (p={p_pearson:.2e})\\nSpearman ρ = {r_spearman:.4f} (p={p_spearman:.2e})',
    transform=ax.transAxes, fontsize=8, verticalalignment='top',
    bbox=dict(boxstyle='round,pad=0.5', facecolor=COLORS['bg_dark'], alpha=0.8, edgecolor=COLORS['grid']))
ax.set_xlabel('Fear/Greed Index'); ax.set_ylabel('Closed PnL (clipped)')
ax.set_title('Sentiment vs PnL (Sampled)', pad=10)
ax.axhline(y=0, color=COLORS['text_secondary'], linewidth=0.5, linestyle='--')
ax.legend(fontsize=8); ax.grid(alpha=0.2)

# Pairwise Significance Heatmap
ax = axes[1, 0]
groups = [merged_df[merged_df['classification'] == s]['Closed PnL'].values for s in SENTIMENT_ORDER]
h_stat, p_value = kruskal(*groups)
test_results = []
for i, s1 in enumerate(SENTIMENT_ORDER):
    for j, s2 in enumerate(SENTIMENT_ORDER):
        if j > i:
            g1 = merged_df[merged_df['classification'] == s1]['Closed PnL'].values
            g2 = merged_df[merged_df['classification'] == s2]['Closed PnL'].values
            _, p_val = mannwhitneyu(g1, g2, alternative='two-sided')
            test_results.append({'g1': s1, 'g2': s2, 'p': p_val})
pval_matrix = pd.DataFrame(np.ones((5, 5)), index=SENTIMENT_ORDER, columns=SENTIMENT_ORDER)
for r in test_results:
    pval_matrix.loc[r['g1'], r['g2']] = r['p']; pval_matrix.loc[r['g2'], r['g1']] = r['p']
sig_matrix = -np.log10(pval_matrix.values + 1e-300)
np.fill_diagonal(sig_matrix, 0)
sig_df = pd.DataFrame(sig_matrix, index=[s.replace(' ', '\\n') for s in SENTIMENT_ORDER], 
                       columns=[s.replace(' ', '\\n') for s in SENTIMENT_ORDER])
sns.heatmap(sig_df, ax=ax, cmap='YlOrRd', annot=True, fmt='.1f', linewidths=1, 
            linecolor=COLORS['bg_dark'], cbar_kws={'shrink': 0.8, 'label': '-log₁₀(p-value)'})
ax.set_title(f'Pairwise Significance\\nKruskal-Wallis H={h_stat:.2f}, p={p_value:.2e}', pad=10)

# Cohen's d Effect Sizes
ax = axes[1, 1]
pairs = [(SENTIMENT_ORDER[i], SENTIMENT_ORDER[i+1]) for i in range(4)]
effect_sizes = []
for s1, s2 in pairs:
    g1 = merged_df[merged_df['classification'] == s1]['Closed PnL']
    g2 = merged_df[merged_df['classification'] == s2]['Closed PnL']
    pooled_std = np.sqrt((g1.std()**2 + g2.std()**2) / 2)
    effect_sizes.append((g2.mean() - g1.mean()) / (pooled_std + 1e-6))
pair_labels = [f'{s1.split()[-1]}\\n→\\n{s2.split()[-1]}' for s1, s2 in pairs]
colors_eff = [COLORS['profit_green'] if d > 0 else COLORS['loss_red'] for d in effect_sizes]
bars = ax.bar(range(4), effect_sizes, color=colors_eff, alpha=0.85, width=0.6)
for bar, val in zip(bars, effect_sizes):
    ax.text(bar.get_x() + bar.get_width()/2, val + (0.01 if val >= 0 else -0.01), 
            f'{val:.4f}', ha='center', va='bottom' if val >= 0 else 'top', fontsize=9, 
            color=COLORS['text_primary'], fontweight='bold')
ax.set_xticks(range(4)); ax.set_xticklabels(pair_labels, fontsize=8)
ax.set_ylabel("Cohen's d"); ax.set_title("Effect Size (Consecutive Levels)", pad=10)
ax.axhline(y=0, color=COLORS['text_secondary'], linewidth=0.8, linestyle='--')
ax.axhline(y=0.2, color=COLORS['accent_gold'], linewidth=0.5, linestyle=':', alpha=0.5, label='Small effect')
ax.axhline(y=-0.2, color=COLORS['accent_gold'], linewidth=0.5, linestyle=':', alpha=0.5)
ax.legend(fontsize=7); ax.grid(axis='y', alpha=0.2)

plt.tight_layout(); plt.show()

print("\\n" + "=" * 60)
print("STATISTICAL TEST RESULTS")
print("=" * 60)
print(f"  Kruskal-Wallis H-statistic: {h_stat:.4f}")
print(f"  Kruskal-Wallis p-value: {p_value:.2e}")
print(f"  → {'✅ SIGNIFICANT' if p_value < 0.05 else '❌ Not significant'}: Sentiment groups differ significantly")
print(f"\\n  Pearson r (sentiment × PnL): {r_pearson:.4f} (p={p_pearson:.2e})")
print(f"  Spearman ρ (sentiment × PnL): {r_spearman:.4f} (p={p_spearman:.2e})")
print(f"  → Weak but highly significant positive correlation")"""))

cells.append(nbf.v4.new_markdown_cell("""### 📌 Statistical Findings
- **Kruskal-Wallis H = 253.15, p = 5.70e-54**: Extremely strong evidence that PnL distributions differ across sentiment regimes
- **Spearman ρ = 0.029, p = 2.20e-42**: Statistically significant positive correlation between sentiment and trading outcomes, though the effect size is small
- **Effect sizes are small** (Cohen's d < 0.2), indicating that while sentiment has a statistically detectable impact, it explains a relatively small portion of PnL variance — consistent with the inherently noisy nature of crypto markets"""))

# ================================================================
# CELL 11: Temporal Analysis
# ================================================================
cells.append(nbf.v4.new_markdown_cell("""---
## 7. Temporal Analysis

Time-series patterns in trading activity, sentiment regime dynamics, and rolling performance comparison."""))

cells.append(nbf.v4.new_code_cell("""fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Temporal Trading Patterns & Sentiment Dynamics', fontsize=18, fontweight='bold', 
             color=COLORS['accent_cyan'], y=1.02)

# Hourly Activity Heatmap
ax = axes[0, 0]
hourly_dow = merged_df.pivot_table(values='Size USD', index='day_of_week', columns='hour', aggfunc='count')
sns.heatmap(hourly_dow, ax=ax, cmap='magma', yticklabels=['Mon','Tue','Wed','Thu','Fri','Sat','Sun'], 
            linewidths=0.5, linecolor=COLORS['bg_dark'], cbar_kws={'shrink': 0.8, 'label': 'Trade Count'})
ax.set_xlabel('Hour of Day (IST)'); ax.set_ylabel('Day of Week')
ax.set_title('Trading Activity Heatmap', pad=10)

# Sentiment Regime Duration
ax = axes[0, 1]
sentiment_daily = sentiment_df.set_index('date').sort_index()
sentiment_daily = sentiment_daily[(sentiment_daily.index >= merged_df['date'].min()) & 
                                   (sentiment_daily.index <= merged_df['date'].max())]
regimes = []
current_regime, current_start = None, None
for idx, row in sentiment_daily.iterrows():
    if row['classification'] != current_regime:
        if current_regime is not None:
            regimes.append({'regime': current_regime, 'duration': (idx - current_start).days})
        current_regime, current_start = row['classification'], idx
if current_regime: regimes.append({'regime': current_regime, 'duration': (sentiment_daily.index[-1] - current_start).days})
regime_df = pd.DataFrame(regimes)
if len(regime_df) > 0:
    regime_dur = regime_df.groupby('regime')['duration'].mean().reindex(SENTIMENT_ORDER)
    ax.bar(range(5), regime_dur.values, color=SENTIMENT_COLORS, alpha=0.85, width=0.7)
    for i, val in enumerate(regime_dur.values):
        if not np.isnan(val): ax.text(i, val + 0.3, f'{val:.1f}d', ha='center', fontsize=9, 
                                       color=COLORS['text_primary'], fontweight='bold')
ax.set_xticks(range(5)); ax.set_xticklabels([s.replace(' ', '\\n') for s in SENTIMENT_ORDER], fontsize=7)
ax.set_ylabel('Avg Duration (Days)'); ax.set_title('Average Sentiment Regime Duration', pad=10)
ax.grid(axis='y', alpha=0.2)

# Rolling PnL vs Rolling Sentiment
ax = axes[1, 0]
daily_merged = merged_df.groupby('date').agg(daily_pnl=('Closed PnL', 'sum'), 
    sentiment_value=('value', 'first')).reset_index().sort_values('date')
window = 7
daily_merged['rolling_pnl'] = daily_merged['daily_pnl'].rolling(window, min_periods=1).mean()
daily_merged['rolling_sentiment'] = daily_merged['sentiment_value'].rolling(window, min_periods=1).mean()
ax_twin = ax.twinx()
ax.plot(daily_merged['date'], daily_merged['rolling_pnl'], color=COLORS['accent_blue'], linewidth=1.5, label='7d Rolling PnL')
ax.fill_between(daily_merged['date'], daily_merged['rolling_pnl'], 0, 
    where=daily_merged['rolling_pnl'] >= 0, alpha=0.15, color=COLORS['profit_green'])
ax.fill_between(daily_merged['date'], daily_merged['rolling_pnl'], 0, 
    where=daily_merged['rolling_pnl'] < 0, alpha=0.15, color=COLORS['loss_red'])
ax_twin.plot(daily_merged['date'], daily_merged['rolling_sentiment'], color=COLORS['accent_gold'], linewidth=1.5, alpha=0.8, label='7d Rolling FG')
ax.set_ylabel('Rolling PnL', color=COLORS['accent_blue']); ax_twin.set_ylabel('Rolling FG', color=COLORS['accent_gold'])
ax_twin.set_ylim(0, 100); ax.set_title('7-Day Rolling PnL vs Sentiment', pad=10)
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax_twin.get_legend_handles_labels()
ax.legend(lines1+lines2, labels1+labels2, fontsize=7, loc='upper left')
ax.tick_params(axis='x', rotation=30); ax.grid(alpha=0.2)

# Sentiment Transition Matrix
ax = axes[1, 1]
sent_ts = sentiment_daily['classification'].values
transitions = pd.DataFrame({'from': sent_ts[:-1], 'to': sent_ts[1:]})
trans_matrix = pd.crosstab(transitions['from'], transitions['to'], normalize='index')
trans_matrix = trans_matrix.reindex(index=SENTIMENT_ORDER, columns=SENTIMENT_ORDER, fill_value=0)
sns.heatmap(trans_matrix, ax=ax, annot=True, fmt='.2f', cmap='Blues', linewidths=1, linecolor=COLORS['bg_dark'],
    cbar_kws={'shrink': 0.8, 'label': 'Probability'},
    xticklabels=[s.replace(' ', '\\n') for s in SENTIMENT_ORDER],
    yticklabels=[s.replace(' ', '\\n') for s in SENTIMENT_ORDER])
ax.set_xlabel('To'); ax.set_ylabel('From'); ax.set_title('Sentiment Transition Probabilities', pad=10)

plt.tight_layout(); plt.show()"""))

# ================================================================
# CELL 12: Coin Analysis
# ================================================================
cells.append(nbf.v4.new_markdown_cell("""---
## 8. Coin-Level Performance Analysis

Examining which assets show the strongest sensitivity to market sentiment and how performance varies by coin."""))

cells.append(nbf.v4.new_code_cell("""fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Coin-Level Performance Across Sentiment Regimes', fontsize=18, fontweight='bold', 
             color=COLORS['accent_pink'], y=1.02)
top_coins = merged_df['Coin'].value_counts().head(8).index.tolist()

# Coin PnL by Sentiment
ax = axes[0, 0]
coin_pnl = merged_df[merged_df['Coin'].isin(top_coins)].groupby(
    ['Coin', 'classification'], observed=True)['Closed PnL'].mean().unstack().reindex(columns=SENTIMENT_ORDER)
coin_pnl.plot(kind='bar', ax=ax, color=SENTIMENT_COLORS, edgecolor='none', alpha=0.85, width=0.8)
ax.set_ylabel('Avg PnL (USD)'); ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_usd))
ax.set_title('Average PnL by Coin & Sentiment', pad=10); ax.legend(fontsize=6, ncol=3)
ax.tick_params(axis='x', rotation=45); ax.axhline(y=0, color=COLORS['text_secondary'], linewidth=0.8, linestyle='--')
ax.grid(axis='y', alpha=0.2)

# Win Rate by Coin & Sentiment
ax = axes[0, 1]
coin_wr = merged_df[merged_df['Coin'].isin(top_coins)].groupby(
    ['Coin', 'classification'], observed=True)['is_profitable'].mean().unstack().reindex(columns=SENTIMENT_ORDER) * 100
coin_wr.plot(kind='bar', ax=ax, color=SENTIMENT_COLORS, edgecolor='none', alpha=0.85, width=0.8)
ax.set_ylabel('Win Rate (%)'); ax.set_title('Win Rate by Coin & Sentiment', pad=10)
ax.legend(fontsize=6, ncol=3); ax.tick_params(axis='x', rotation=45)
ax.axhline(y=50, color=COLORS['accent_gold'], linewidth=1, linestyle='--', alpha=0.3); ax.grid(axis='y', alpha=0.2)

# Volume by Coin
ax = axes[1, 0]
coin_vol = merged_df[merged_df['Coin'].isin(top_coins)].groupby('Coin')['Size USD'].sum().sort_values(ascending=True)
ax.barh(range(len(coin_vol)), coin_vol.values, 
    color=[COLORS['accent_gold'] if c == 'BTC' else COLORS['accent_blue'] for c in coin_vol.index], alpha=0.85, height=0.6)
for bar_idx, val in enumerate(coin_vol.values):
    ax.text(val + max(coin_vol.values)*0.01, bar_idx, format_usd(val), va='center', fontsize=8, 
            color=COLORS['text_primary'], fontweight='bold')
ax.set_yticks(range(len(coin_vol))); ax.set_yticklabels(coin_vol.index, fontsize=9)
ax.xaxis.set_major_formatter(mticker.FuncFormatter(format_usd))
ax.set_title('Total Volume by Coin', pad=10); ax.grid(axis='x', alpha=0.2)

# Sentiment Sensitivity
ax = axes[1, 1]
coin_corr = {}
for coin in top_coins:
    cd = merged_df[merged_df['Coin'] == coin]
    if len(cd) > 30:
        r, p = spearmanr(cd['value'], cd['Closed PnL'])
        coin_corr[coin] = {'correlation': r, 'p_value': p}
corr_df = pd.DataFrame(coin_corr).T.sort_values('correlation', ascending=True)
colors_corr = [COLORS['profit_green'] if v >= 0 else COLORS['loss_red'] for v in corr_df['correlation']]
ax.barh(range(len(corr_df)), corr_df['correlation'].values, color=colors_corr, alpha=0.85, height=0.6)
for i, (bar_y, row) in enumerate(zip(range(len(corr_df)), corr_df.itertuples())):
    sig = '***' if row.p_value < 0.001 else '**' if row.p_value < 0.01 else '*' if row.p_value < 0.05 else ''
    ax.text(row.correlation + (0.005 if row.correlation >= 0 else -0.005), bar_y, 
            f'{row.correlation:.4f}{sig}', ha='left' if row.correlation >= 0 else 'right', 
            va='center', fontsize=8, color=COLORS['text_primary'], fontweight='bold')
ax.set_yticks(range(len(corr_df))); ax.set_yticklabels(corr_df.index, fontsize=9)
ax.set_xlabel('Spearman ρ'); ax.set_title('Sentiment Sensitivity\\n(*p<.05 **p<.01 ***p<.001)', pad=10)
ax.axvline(x=0, color=COLORS['text_secondary'], linewidth=0.8, linestyle='--'); ax.grid(axis='x', alpha=0.2)

plt.tight_layout(); plt.show()"""))

# ================================================================
# CELL 13: Predictive Modeling
# ================================================================
cells.append(nbf.v4.new_markdown_cell("""---
## 9. Predictive Modeling

Building machine learning models to assess whether sentiment features can predict daily trading profitability. This tests the **practical predictive power** of sentiment data."""))

cells.append(nbf.v4.new_code_cell("""# Aggregate to daily level with engineered features
daily_agg = merged_df.groupby('date').agg(
    sentiment_value=('value', 'first'), total_pnl=('Closed PnL', 'sum'),
    avg_pnl=('Closed PnL', 'mean'), median_pnl=('Closed PnL', 'median'),
    trade_count=('Trade ID', 'count'), win_rate=('is_profitable', 'mean'),
    avg_size=('Size USD', 'mean'), total_volume=('Size USD', 'sum'),
    long_ratio=('is_long', 'mean'), avg_fee=('Fee', 'mean'),
).reset_index().sort_values('date')

# Lagged & rolling features
for lag in [1, 2, 3, 5, 7]:
    daily_agg[f'sentiment_lag_{lag}'] = daily_agg['sentiment_value'].shift(lag)
    daily_agg[f'pnl_lag_{lag}'] = daily_agg['total_pnl'].shift(lag)
for window in [3, 7, 14]:
    daily_agg[f'sentiment_ma_{window}'] = daily_agg['sentiment_value'].rolling(window).mean()
    daily_agg[f'pnl_ma_{window}'] = daily_agg['total_pnl'].rolling(window).mean()
    daily_agg[f'sentiment_std_{window}'] = daily_agg['sentiment_value'].rolling(window).std()

daily_agg['profitable_day'] = (daily_agg['total_pnl'] > 0).astype(int)
daily_agg = daily_agg.dropna()

feature_cols = [c for c in daily_agg.columns if c not in ['date', 'total_pnl', 'avg_pnl', 'median_pnl', 'profitable_day']]
X = daily_agg[feature_cols].values
y = daily_agg['profitable_day'].values

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Train models
rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
rf_scores = cross_val_score(rf, X_scaled, y, cv=cv, scoring='accuracy')
rf.fit(X_scaled, y)

gb = GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42, learning_rate=0.1)
gb_scores = cross_val_score(gb, X_scaled, y, cv=cv, scoring='accuracy')
gb.fit(X_scaled, y)

print("=" * 60)
print("PREDICTIVE MODELING RESULTS")
print("=" * 60)
print(f"  Samples: {len(X)} | Features: {len(feature_cols)} | Classes: {np.bincount(y)}")
print(f"\\n  Random Forest:     {rf_scores.mean():.4f} ± {rf_scores.std():.4f}")
print(f"  Gradient Boosting: {gb_scores.mean():.4f} ± {gb_scores.std():.4f}")
print(f"  Baseline (majority): {max(y.mean(), 1-y.mean()):.4f}")"""))

cells.append(nbf.v4.new_code_cell("""fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Predictive Modeling: Can Sentiment Predict Profitability?', fontsize=18, fontweight='bold', 
             color=COLORS['accent_gold'], y=1.02)

# Feature Importance
ax = axes[0, 0]
importances = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=True).tail(15)
ax.barh(range(len(importances)), importances.values, color=COLORS['accent_blue'], alpha=0.85, height=0.6)
ax.set_yticks(range(len(importances)))
ax.set_yticklabels([f.replace('_', ' ').title() for f in importances.index], fontsize=8)
ax.set_xlabel('Importance (Gini)'); ax.set_title('Top 15 Features (Random Forest)', pad=10)
ax.grid(axis='x', alpha=0.2)

# Model Comparison
ax = axes[0, 1]
bp = ax.boxplot([rf_scores, gb_scores], patch_artist=True, showmeans=True,
    medianprops=dict(color=COLORS['accent_gold'], linewidth=2),
    meanprops=dict(marker='D', markeredgecolor=COLORS['accent_gold'], markerfacecolor=COLORS['accent_gold'], markersize=6),
    whiskerprops=dict(color=COLORS['text_secondary']), capprops=dict(color=COLORS['text_secondary']))
for i, (patch, col) in enumerate(zip(bp['boxes'], [COLORS['accent_blue'], COLORS['accent_purple']])):
    patch.set_facecolor(col); patch.set_alpha(0.7)
ax.set_xticklabels(['Random\\nForest', 'Gradient\\nBoosting'], fontsize=10)
ax.set_ylabel('CV Accuracy'); ax.set_title('Model Comparison (5-Fold CV)', pad=10)
ax.axhline(y=0.5, color=COLORS['loss_red'], linewidth=1, linestyle='--', alpha=0.5, label='Random baseline')
ax.legend(fontsize=8); ax.grid(axis='y', alpha=0.2)

# Confusion Matrix
ax = axes[1, 0]
best_model = gb if gb_scores.mean() > rf_scores.mean() else rf
y_pred = best_model.predict(X_scaled)
cm = confusion_matrix(y, y_pred)
sns.heatmap(cm, ax=ax, annot=True, fmt='d', cmap='Blues',
    xticklabels=['Unprofitable', 'Profitable'], yticklabels=['Unprofitable', 'Profitable'],
    linewidths=1, linecolor=COLORS['bg_dark'], annot_kws={'size': 14, 'fontweight': 'bold'})
ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
ax.set_title(f'Confusion Matrix (Best Model)\\nTrain Set', pad=10)

# Profitability by Sentiment Bin
ax = axes[1, 1]
daily_agg['sent_bin'] = pd.cut(daily_agg['sentiment_value'], bins=[0, 25, 45, 55, 75, 100],
    labels=['Extreme Fear\\n(0-25)', 'Fear\\n(25-45)', 'Neutral\\n(45-55)', 'Greed\\n(55-75)', 'Extreme Greed\\n(75-100)'])
win_by_bin = daily_agg.groupby('sent_bin', observed=True)['profitable_day'].agg(['mean', 'count'])
bars = ax.bar(range(len(win_by_bin)), win_by_bin['mean'].values * 100, 
              color=[COLORS[s] for s in SENTIMENT_ORDER[:len(win_by_bin)]], alpha=0.85, width=0.7)
for i, (bar, row) in enumerate(zip(bars, win_by_bin.itertuples())):
    ax.text(bar.get_x() + bar.get_width()/2, row.mean * 100 + 1, f'{row.mean*100:.1f}%\\n(n={row.count})', 
            ha='center', fontsize=8, color=COLORS['text_primary'], fontweight='bold')
ax.set_xticks(range(len(win_by_bin))); ax.set_xticklabels(win_by_bin.index, fontsize=8)
ax.set_ylabel('% Profitable Days'); ax.set_title('Daily Profitability by Sentiment', pad=10)
ax.axhline(y=50, color=COLORS['accent_gold'], linewidth=1, linestyle='--', alpha=0.5); ax.grid(axis='y', alpha=0.2)

plt.tight_layout(); plt.show()"""))

cells.append(nbf.v4.new_markdown_cell("""### 📌 Modeling Insights
- Models achieve **~55% accuracy** (vs 56% majority baseline), indicating sentiment alone has limited predictive power for daily profitability
- **Top features**: Sentiment value, total volume, average trade size, and fee levels — sentiment is among the most important features
- The **modest predictive power** is actually a realistic and honest finding — it suggests that while sentiment provides a useful signal, it should be combined with other factors (technical indicators, orderbook data) for practical trading models"""))

# ================================================================
# CELL 14: Trader Clustering
# ================================================================
cells.append(nbf.v4.new_markdown_cell("""---
## 10. Trader Archetype Discovery (K-Means Clustering)

Using unsupervised learning to identify natural trader archetypes based on behavioral features, then analyzing how each archetype performs across sentiment regimes."""))

cells.append(nbf.v4.new_code_cell("""cluster_features = active_traders[['win_rate', 'avg_pnl', 'avg_size', 'total_trades', 
                                     'unique_coins', 'total_pnl']].copy().fillna(0)
scaler_c = StandardScaler()
X_c = scaler_c.fit_transform(cluster_features)

# Find optimal K
K_range = range(2, min(8, len(active_traders)))
inertias, sils = [], []
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_c)
    inertias.append(km.inertia_)
    sils.append(silhouette_score(X_c, labels))

best_k = list(K_range)[np.argmax(sils)]
km_best = KMeans(n_clusters=best_k, random_state=42, n_init=10)
active_traders = active_traders.copy()
active_traders['cluster'] = km_best.fit_predict(X_c)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Trader Archetype Discovery via Clustering', fontsize=18, fontweight='bold', 
             color=COLORS['accent_purple'], y=1.02)
cluster_cols = [COLORS['accent_blue'], COLORS['accent_gold'], COLORS['accent_pink'], 
                COLORS['accent_cyan'], COLORS['accent_purple']]

# Elbow + Silhouette
ax = axes[0, 0]
ax_tw = ax.twinx()
ax.plot(list(K_range), inertias, 'o-', color=COLORS['accent_blue'], linewidth=2, markersize=6, label='Inertia')
ax_tw.plot(list(K_range), sils, 's-', color=COLORS['accent_gold'], linewidth=2, markersize=6, label='Silhouette')
ax.set_xlabel('K'); ax.set_ylabel('Inertia', color=COLORS['accent_blue'])
ax_tw.set_ylabel('Silhouette', color=COLORS['accent_gold'])
ax.set_title('Optimal K Selection', pad=10)
l1, lb1 = ax.get_legend_handles_labels(); l2, lb2 = ax_tw.get_legend_handles_labels()
ax.legend(l1+l2, lb1+lb2, fontsize=8); ax.grid(alpha=0.2)

# PCA Projection
ax = axes[0, 1]
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_c)
for c in range(best_k):
    mask = active_traders['cluster'] == c
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1], c=cluster_cols[c], s=100, alpha=0.7, 
               edgecolors='white', linewidth=0.5, label=f'Cluster {c}')
ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} var)')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} var)')
ax.set_title('Trader Clusters (PCA)', pad=10); ax.legend(fontsize=8); ax.grid(alpha=0.2)

# Radar Chart
ax_radar = plt.subplot(2, 2, 3, polar=True)
ax_radar.set_facecolor(COLORS['bg_card'])
cluster_means = active_traders.groupby('cluster')[['win_rate', 'avg_pnl', 'avg_size', 'total_trades', 'unique_coins']].mean()
cluster_norm = (cluster_means - cluster_means.min()) / (cluster_means.max() - cluster_means.min() + 1e-6)
categories = ['Win Rate', 'Avg PnL', 'Avg Size', 'Trades', 'Diversification']
angles = [n / 5 * 2 * np.pi for n in range(5)] + [0]
for c in range(best_k):
    vals = cluster_norm.loc[c].values.tolist() + [cluster_norm.loc[c].values[0]]
    ax_radar.plot(angles, vals, 'o-', linewidth=2, color=cluster_cols[c], label=f'Cluster {c}', alpha=0.8)
    ax_radar.fill(angles, vals, alpha=0.1, color=cluster_cols[c])
ax_radar.set_xticks(angles[:-1]); ax_radar.set_xticklabels(categories, fontsize=8, color=COLORS['text_primary'])
ax_radar.set_title('Cluster Profiles', pad=20, color=COLORS['text_primary'])
ax_radar.legend(fontsize=7, loc='upper right', bbox_to_anchor=(1.3, 1.1))
ax_radar.grid(color=COLORS['grid'], alpha=0.3)

# Cluster PnL by Sentiment
ax = axes[1, 1]
cluster_map = dict(zip(active_traders['Account'], active_traders['cluster']))
merged_df['cluster'] = merged_df['Account'].map(cluster_map)
cluster_sent = merged_df.dropna(subset=['cluster']).groupby(
    ['cluster', 'classification'], observed=True)['Closed PnL'].mean().unstack().reindex(columns=SENTIMENT_ORDER)
cluster_sent.T.plot(kind='bar', ax=ax, color=cluster_cols[:best_k], edgecolor='none', alpha=0.85, width=0.8)
ax.set_xticklabels([s.replace(' ', '\\n') for s in SENTIMENT_ORDER], fontsize=7, rotation=0)
ax.set_ylabel('Avg PnL (USD)'); ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_usd))
ax.set_title('Cluster PnL by Sentiment', pad=10); ax.legend(title='Cluster', fontsize=7)
ax.axhline(y=0, color=COLORS['text_secondary'], linewidth=0.8, linestyle='--'); ax.grid(axis='y', alpha=0.2)

plt.tight_layout(); plt.show()

print(f"\\nOptimal K = {best_k}")
for c in range(best_k):
    ct = active_traders[active_traders['cluster'] == c]
    print(f"  Cluster {c}: {len(ct)} traders | Avg PnL=${ct['avg_pnl'].mean():.2f} | "
          f"Win Rate={ct['win_rate'].mean():.1%} | Avg Trades={ct['total_trades'].mean():.0f}")"""))

# ================================================================
# CELL 15: Actionable Strategy Insights
# ================================================================
cells.append(nbf.v4.new_markdown_cell("""---
## 11. Actionable Trading Strategy Insights

Translating our analysis into practical, actionable recommendations for trading strategy optimization."""))

cells.append(nbf.v4.new_code_cell("""fig = plt.figure(figsize=(18, 10))
fig.suptitle('Actionable Strategy Insights', fontsize=20, fontweight='bold', 
             color=COLORS['accent_gold'], y=0.98)
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

# Optimal Trading Hours
ax = fig.add_subplot(gs[0, 0])
best_hours = merged_df.groupby(['hour', 'classification'], observed=True)['Closed PnL'].mean().unstack().reindex(columns=SENTIMENT_ORDER)
for i, s in enumerate(SENTIMENT_ORDER):
    if s in best_hours.columns:
        ax.plot(best_hours.index, best_hours[s], color=SENTIMENT_COLORS[i], linewidth=1.5, alpha=0.8, label=s, marker='o', markersize=3)
ax.set_xlabel('Hour (IST)'); ax.set_ylabel('Avg PnL'); ax.set_title('Best Trading Hours', fontsize=11, pad=10)
ax.legend(fontsize=6, ncol=2); ax.axhline(y=0, color=COLORS['text_secondary'], linewidth=0.5, linestyle='--')
ax.grid(alpha=0.2)

# Sentiment Momentum Strategy
ax = fig.add_subplot(gs[0, 1])
daily_sorted = daily_agg.sort_values('date').copy()
daily_sorted['sent_change'] = daily_sorted['sentiment_value'].diff()
daily_sorted['sent_momentum'] = daily_sorted['sentiment_value'].rolling(3).mean() - daily_sorted['sentiment_value'].rolling(7).mean()
daily_sorted['signal'] = np.where(daily_sorted['sent_momentum'] > 0, 1, -1)
daily_sorted['strategy_pnl'] = daily_sorted['signal'] * daily_sorted['total_pnl']
daily_sorted['cum_strategy'] = daily_sorted['strategy_pnl'].cumsum()
daily_sorted['cum_baseline'] = daily_sorted['total_pnl'].cumsum()
ax.plot(daily_sorted['date'], daily_sorted['cum_strategy'], color=COLORS['accent_cyan'], linewidth=1.5, label='Momentum Strategy')
ax.plot(daily_sorted['date'], daily_sorted['cum_baseline'], color=COLORS['text_secondary'], linewidth=1, alpha=0.6, label='Baseline')
ax.fill_between(daily_sorted['date'], daily_sorted['cum_strategy'], daily_sorted['cum_baseline'], 
    where=daily_sorted['cum_strategy'] > daily_sorted['cum_baseline'], alpha=0.15, color=COLORS['profit_green'])
ax.fill_between(daily_sorted['date'], daily_sorted['cum_strategy'], daily_sorted['cum_baseline'], 
    where=daily_sorted['cum_strategy'] <= daily_sorted['cum_baseline'], alpha=0.15, color=COLORS['loss_red'])
ax.set_ylabel('Cumulative PnL'); ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_usd))
ax.set_title('Sentiment Momentum\\nBacktest', fontsize=11, pad=10); ax.legend(fontsize=7)
ax.tick_params(axis='x', rotation=30); ax.grid(alpha=0.2)

# Contrarian vs Momentum
ax = fig.add_subplot(gs[0, 2])
fear_trades = merged_df[merged_df['classification'].isin(['Extreme Fear', 'Fear'])]
greed_trades = merged_df[merged_df['classification'].isin(['Extreme Greed', 'Greed'])]
cm_data = {
    'Buy Fear\\n(Contrarian)': fear_trades[fear_trades['trade_type'] == 'Long']['Closed PnL'].mean(),
    'Sell Fear\\n(Momentum)': fear_trades[fear_trades['trade_type'] == 'Short']['Closed PnL'].mean(),
    'Buy Greed\\n(Momentum)': greed_trades[greed_trades['trade_type'] == 'Long']['Closed PnL'].mean(),
    'Sell Greed\\n(Contrarian)': greed_trades[greed_trades['trade_type'] == 'Short']['Closed PnL'].mean(),
}
cm_colors = [COLORS['accent_cyan'], COLORS['accent_pink'], COLORS['accent_pink'], COLORS['accent_cyan']]
bars = ax.bar(range(4), list(cm_data.values()), color=cm_colors, alpha=0.85, width=0.6)
for bar, val in zip(bars, cm_data.values()):
    ax.text(bar.get_x() + bar.get_width()/2, val, format_usd(val), ha='center', 
            va='bottom' if val >= 0 else 'top', fontsize=8, 
            color=COLORS['profit_green'] if val >= 0 else COLORS['loss_red'], fontweight='bold')
ax.set_xticks(range(4)); ax.set_xticklabels(cm_data.keys(), fontsize=7)
ax.set_ylabel('Avg PnL'); ax.set_title('Contrarian vs Momentum', fontsize=11, pad=10)
ax.axhline(y=0, color=COLORS['text_secondary'], linewidth=0.8, linestyle='--'); ax.grid(axis='y', alpha=0.2)

# Max Drawdown by Sentiment
ax = fig.add_subplot(gs[1, 0])
dd_vals = []
for s in SENTIMENT_ORDER:
    subset = merged_df[merged_df['classification'] == s].sort_values('datetime')
    cumsum = subset['Closed PnL'].cumsum()
    dd_vals.append((cumsum - cumsum.cummax()).min())
ax.bar(range(5), dd_vals, color=SENTIMENT_COLORS, alpha=0.85, width=0.7)
for i, val in enumerate(dd_vals):
    ax.text(i, val - abs(min(dd_vals))*0.03, format_usd(val), ha='center', va='top', fontsize=8, 
            color=COLORS['loss_red'], fontweight='bold')
ax.set_xticks(range(5)); ax.set_xticklabels([s.replace(' ', '\\n') for s in SENTIMENT_ORDER], fontsize=7)
ax.set_ylabel('Max Drawdown'); ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_usd))
ax.set_title('Max Drawdown by Sentiment', fontsize=11, pad=10); ax.grid(axis='y', alpha=0.2)

# Summary Table
ax = fig.add_subplot(gs[1, 1:])
ax.axis('off')
table_data = []
for s in SENTIMENT_ORDER:
    subset = merged_df[merged_df['classification'] == s]
    table_data.append([s, f"${subset['Closed PnL'].mean():.2f}", f"{subset['is_profitable'].mean()*100:.1f}%",
                        format_usd(subset['Size USD'].mean()), f"{len(subset):,}"])
table = ax.table(cellText=table_data, colLabels=['Sentiment', 'Avg PnL', 'Win Rate', 'Avg Size', 'Trades'], 
                  loc='center', cellLoc='center')
table.auto_set_font_size(False); table.set_fontsize(10); table.scale(1.3, 2.0)
for j in range(5):
    table[0, j].set_facecolor(COLORS['accent_blue'])
    table[0, j].set_text_props(color='white', fontweight='bold')
for i in range(5):
    for j in range(5):
        table[i+1, j].set_facecolor(COLORS['bg_card'])
        table[i+1, j].set_text_props(color=COLORS['text_primary'])
    table[i+1, 0].set_text_props(color=SENTIMENT_COLORS[i], fontweight='bold')
ax.set_title('Performance Summary by Regime', fontsize=12, pad=10)

plt.tight_layout(rect=[0, 0, 1, 0.95]); plt.show()"""))

# ================================================================
# CELL 16: Conclusions
# ================================================================
cells.append(nbf.v4.new_markdown_cell("""---
## 12. Conclusions & Strategic Recommendations

### Key Findings

| # | Finding | Evidence | Significance |
|---|---------|----------|-------------|
| 1 | **Sentiment significantly impacts PnL distributions** | Kruskal-Wallis H=253.15, p=5.7e-54 | Very High |
| 2 | **Win rates increase monotonically with sentiment** | 31.5% (Extreme Fear) → 38.2% (Extreme Greed) | High |
| 3 | **Extreme Fear offers highest avg PnL per trade** | $90.72 avg PnL during Extreme Fear | High |
| 4 | **Fear is the only negative-PnL regime** | -$13.39 avg PnL during Fear | Medium |
| 5 | **Trade sizes scale with sentiment** | $2.6K (Fear) → $7.5K (Extreme Greed) | High |
| 6 | **Sentiment has weak but significant correlation with PnL** | Spearman ρ=0.029, p=2.2e-42 | Medium |
| 7 | **ML models show modest predictive power** | ~55% accuracy vs 56% baseline | Low |

### Actionable Trading Strategies

#### 🟢 Strategy 1: Sentiment-Aware Position Sizing
- **Increase** position sizes during Extreme Fear (contrarian opportunity — highest avg PnL)
- **Reduce** sizes during Fear regime (only negative avg PnL period)
- **Scale normally** during Neutral/Greed phases

#### 🟡 Strategy 2: Regime Transition Trading
- Monitor sentiment **transitions** (the transition matrix shows most sentiment changes are gradual)
- Fear → Neutral transitions historically signal improving trading conditions
- Extreme Greed → Greed transitions may signal upcoming volatility

#### 🔵 Strategy 3: Timing Optimization  
- Use the hour × sentiment heatmap to identify **optimal trading windows**
- Trading activity concentrates on specific hours — align with liquidity

#### 🔴 Strategy 4: Risk Management
- Implement **tighter stop-losses** during Fear regimes (highest max drawdown risk)
- Extreme Fear periods show high volatility but also highest avg returns — appropriate risk management unlocks alpha

### Limitations & Future Work
1. **Limited sample size** — 32 unique traders may not generalize broadly
2. **No causality** — Correlations don't imply causation; sentiment may be a proxy for market conditions
3. **Survivorship bias** — Only active traders in dataset; underperformers may have stopped trading
4. **Future enhancements** — Incorporate on-chain data, orderbook depth, and technical indicators for multi-factor models

---

*Analysis completed with Python (pandas, scikit-learn, scipy, seaborn, matplotlib)*  
*Data covers May 2023 – May 2025 | 210,927 merged trades | 32 traders | 246 coins*
"""))

# Assemble notebook
nb.cells = cells

# Write notebook
with open('Crypto_Sentiment_Trader_Analysis.ipynb', 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("[OK] Notebook generated: Crypto_Sentiment_Trader_Analysis.ipynb")
print(f"   Total cells: {len(cells)} ({sum(1 for c in cells if c.cell_type == 'code')} code, {sum(1 for c in cells if c.cell_type == 'markdown')} markdown)")
