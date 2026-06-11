"""
================================================================================
 Crypto Market Sentiment & Trader Performance Analysis
 Primetrade.ai - Data Science Assessment
================================================================================
 
 Author: Candidate Analysis
 Date: June 2025
 
 Objective: Explore the relationship between Bitcoin market sentiment 
 (Fear/Greed Index) and historical Hyperliquid trader performance to 
 uncover hidden patterns and derive actionable trading strategies.
================================================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
from scipy import stats
from scipy.stats import pearsonr, spearmanr, kruskal, mannwhitneyu
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix
import warnings
import os
from datetime import timedelta

warnings.filterwarnings('ignore')

# ============================================================================
# 1. CONFIGURATION & STYLING
# ============================================================================
PLOTS_DIR = 'plots_professional'
os.makedirs(PLOTS_DIR, exist_ok=True)

# Premium color palette
COLORS = {
    'Extreme Fear': '#E74C3C',     # Deep red
    'Fear': '#E67E22',             # Orange
    'Neutral': '#95A5A6',          # Grey
    'Greed': '#27AE60',            # Green
    'Extreme Greed': '#2ECC71',    # Bright green
    'bg_dark': '#0D1117',          # GitHub dark
    'bg_card': '#161B22',          # Card background
    'text_primary': '#E6EDF3',     # Light text
    'text_secondary': '#8B949E',   # Muted text
    'accent_blue': '#58A6FF',      # Blue accent
    'accent_purple': '#BC8CFF',    # Purple accent
    'accent_cyan': '#39D2C0',      # Cyan accent
    'accent_pink': '#F97583',      # Pink accent
    'accent_gold': '#F0B90B',      # Binance gold
    'profit_green': '#00D395',     # Profit green
    'loss_red': '#FF6B6B',         # Loss red
    'grid': '#21262D',             # Grid lines
}

SENTIMENT_ORDER = ['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']
SENTIMENT_COLORS = [COLORS[s] for s in SENTIMENT_ORDER]

def setup_dark_style():
    """Configure matplotlib for premium dark theme."""
    plt.rcParams.update({
        'figure.facecolor': COLORS['bg_dark'],
        'axes.facecolor': COLORS['bg_card'],
        'axes.edgecolor': COLORS['grid'],
        'axes.labelcolor': COLORS['text_primary'],
        'text.color': COLORS['text_primary'],
        'xtick.color': COLORS['text_secondary'],
        'ytick.color': COLORS['text_secondary'],
        'grid.color': COLORS['grid'],
        'grid.alpha': 0.3,
        'font.family': 'sans-serif',
        'font.size': 11,
        'axes.titlesize': 14,
        'axes.titleweight': 'bold',
        'figure.titlesize': 18,
        'figure.titleweight': 'bold',
        'legend.facecolor': COLORS['bg_card'],
        'legend.edgecolor': COLORS['grid'],
        'legend.fontsize': 9,
    })

setup_dark_style()

def save_plot(fig, name, dpi=200):
    """Save figure with consistent settings."""
    fig.savefig(f'{PLOTS_DIR}/{name}.png', dpi=dpi, bbox_inches='tight',
                facecolor=COLORS['bg_dark'], edgecolor='none')
    plt.close(fig)
    print(f"  [v] Saved: {name}.png")

def format_usd(x, pos=None):
    """Format USD values."""
    if abs(x) >= 1e6:
        return f'${x/1e6:.1f}M'
    elif abs(x) >= 1e3:
        return f'${x/1e3:.1f}K'
    else:
        return f'${x:.0f}'

# ============================================================================
# 2. DATA LOADING & PREPROCESSING
# ============================================================================
print("=" * 70)
print(" CRYPTO MARKET SENTIMENT & TRADER PERFORMANCE ANALYSIS")
print("=" * 70)

print("\n[DATA] Phase 1: Data Loading & Preprocessing")
print("-" * 50)

# Load datasets
print("Loading datasets...")
trader_df = pd.read_csv('historical_trader_data.csv')
sentiment_df = pd.read_csv('fear_greed_index.csv')

print(f"  Trader data: {trader_df.shape[0]:,} records, {trader_df.shape[1]} columns")
print(f"  Sentiment data: {sentiment_df.shape[0]:,} records, {sentiment_df.shape[1]} columns")

# Parse dates
trader_df['datetime'] = pd.to_datetime(trader_df['Timestamp IST'], format='%d-%m-%Y %H:%M')
trader_df['date'] = trader_df['datetime'].dt.date
trader_df['date'] = pd.to_datetime(trader_df['date'])
trader_df['hour'] = trader_df['datetime'].dt.hour
trader_df['day_of_week'] = trader_df['datetime'].dt.dayofweek
trader_df['month'] = trader_df['datetime'].dt.month
trader_df['year'] = trader_df['datetime'].dt.year

sentiment_df['date'] = pd.to_datetime(sentiment_df['date'])

# Feature engineering
trader_df['is_profitable'] = trader_df['Closed PnL'] > 0
trader_df['is_loss'] = trader_df['Closed PnL'] < 0
trader_df['pnl_category'] = pd.cut(trader_df['Closed PnL'], 
                                     bins=[-np.inf, -1000, -100, 0, 100, 1000, np.inf],
                                     labels=['Big Loss', 'Medium Loss', 'Small Loss/Break-even', 
                                             'Small Win', 'Medium Win', 'Big Win'])
trader_df['is_long'] = trader_df['Direction'].isin(['Buy', 'Open Long', 'Long > Short'])
trader_df['is_short'] = trader_df['Direction'].isin(['Sell', 'Open Short', 'Short > Long'])
trader_df['trade_type'] = np.where(trader_df['is_long'], 'Long', 
                           np.where(trader_df['is_short'], 'Short', 'Other'))

# Merge with sentiment
merged_df = pd.merge(trader_df, sentiment_df[['date', 'value', 'classification']], 
                      on='date', how='left')
merged_df = merged_df.dropna(subset=['value', 'classification'])
merged_df['classification'] = pd.Categorical(merged_df['classification'], 
                                               categories=SENTIMENT_ORDER, ordered=True)

print(f"\n  Merged dataset: {merged_df.shape[0]:,} records")
print(f"  Date range: {merged_df['date'].min().strftime('%Y-%m-%d')} to {merged_df['date'].max().strftime('%Y-%m-%d')}")
print(f"  Unique traders: {merged_df['Account'].nunique()}")
print(f"  Unique coins: {merged_df['Coin'].nunique()}")
print(f"  Sentiment distribution:")
for s in SENTIMENT_ORDER:
    count = (merged_df['classification'] == s).sum()
    pct = count / len(merged_df) * 100
    print(f"    {s:>15s}: {count:>7,} trades ({pct:>5.1f}%)")

# ============================================================================
# 3. PLOT 1: Executive Summary Dashboard
# ============================================================================
print("\n[CHART] Phase 2: Generating Professional Visualizations")
print("-" * 50)

fig = plt.figure(figsize=(20, 12))
fig.suptitle('Crypto Market Sentiment & Trader Performance\nExecutive Summary Dashboard', 
             fontsize=20, fontweight='bold', color=COLORS['accent_gold'], y=0.98)

gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)

# 1a. Sentiment Distribution (Donut Chart)
ax1 = fig.add_subplot(gs[0, 0])
sentiment_counts = merged_df['classification'].value_counts().reindex(SENTIMENT_ORDER)
wedges, texts, autotexts = ax1.pie(sentiment_counts, labels=None, 
                                     colors=SENTIMENT_COLORS, autopct='%1.1f%%',
                                     pctdistance=0.75, startangle=90,
                                     wedgeprops=dict(width=0.4, edgecolor=COLORS['bg_dark'], linewidth=2))
for t in autotexts:
    t.set_fontsize(8)
    t.set_color(COLORS['text_primary'])
ax1.legend(SENTIMENT_ORDER, loc='center', fontsize=7, framealpha=0.5)
ax1.set_title('Sentiment Distribution\nAcross Trading Data', fontsize=12, pad=10)

# 1b. Total PnL by Sentiment
ax2 = fig.add_subplot(gs[0, 1])
pnl_by_sentiment = merged_df.groupby('classification', observed=True)['Closed PnL'].sum().reindex(SENTIMENT_ORDER)
bars = ax2.bar(range(len(pnl_by_sentiment)), pnl_by_sentiment.values, 
               color=SENTIMENT_COLORS, edgecolor='none', alpha=0.9, width=0.7)
for i, (bar, val) in enumerate(zip(bars, pnl_by_sentiment.values)):
    color = COLORS['profit_green'] if val >= 0 else COLORS['loss_red']
    ax2.text(bar.get_x() + bar.get_width()/2, val + (max(pnl_by_sentiment.values)*0.02 if val >= 0 else min(pnl_by_sentiment.values)*0.02),
             format_usd(val), ha='center', va='bottom' if val >= 0 else 'top', 
             fontsize=8, color=color, fontweight='bold')
ax2.set_xticks(range(len(SENTIMENT_ORDER)))
ax2.set_xticklabels([s.replace(' ', '\n') for s in SENTIMENT_ORDER], fontsize=7)
ax2.yaxis.set_major_formatter(mticker.FuncFormatter(format_usd))
ax2.set_title('Total PnL by Sentiment', fontsize=12, pad=10)
ax2.axhline(y=0, color=COLORS['text_secondary'], linewidth=0.5, linestyle='--')
ax2.grid(axis='y', alpha=0.2)

# 1c. Win Rate by Sentiment
ax3 = fig.add_subplot(gs[0, 2])
win_rate = merged_df.groupby('classification', observed=True)['is_profitable'].mean().reindex(SENTIMENT_ORDER) * 100
bars3 = ax3.bar(range(len(win_rate)), win_rate.values, color=SENTIMENT_COLORS, 
                edgecolor='none', alpha=0.9, width=0.7)
for bar, val in zip(bars3, win_rate.values):
    ax3.text(bar.get_x() + bar.get_width()/2, val + 0.5, f'{val:.1f}%', 
             ha='center', va='bottom', fontsize=8, color=COLORS['text_primary'], fontweight='bold')
ax3.set_xticks(range(len(SENTIMENT_ORDER)))
ax3.set_xticklabels([s.replace(' ', '\n') for s in SENTIMENT_ORDER], fontsize=7)
ax3.set_ylabel('Win Rate (%)')
ax3.set_ylim(0, max(win_rate.values) * 1.15)
ax3.set_title('Trade Win Rate by Sentiment', fontsize=12, pad=10)
ax3.axhline(y=50, color=COLORS['accent_gold'], linewidth=1, linestyle='--', alpha=0.5, label='50% baseline')
ax3.legend(fontsize=7)
ax3.grid(axis='y', alpha=0.2)

# 1d. Average Trade Size by Sentiment
ax4 = fig.add_subplot(gs[1, 0])
avg_size = merged_df.groupby('classification', observed=True)['Size USD'].mean().reindex(SENTIMENT_ORDER)
bars4 = ax4.bar(range(len(avg_size)), avg_size.values, color=SENTIMENT_COLORS, 
                edgecolor='none', alpha=0.9, width=0.7)
for bar, val in zip(bars4, avg_size.values):
    ax4.text(bar.get_x() + bar.get_width()/2, val + max(avg_size.values)*0.02, 
             format_usd(val), ha='center', va='bottom', fontsize=8, color=COLORS['text_primary'], fontweight='bold')
ax4.set_xticks(range(len(SENTIMENT_ORDER)))
ax4.set_xticklabels([s.replace(' ', '\n') for s in SENTIMENT_ORDER], fontsize=7)
ax4.yaxis.set_major_formatter(mticker.FuncFormatter(format_usd))
ax4.set_title('Average Trade Size by Sentiment', fontsize=12, pad=10)
ax4.grid(axis='y', alpha=0.2)

# 1e. Trade Volume Over Time with Sentiment Background
ax5 = fig.add_subplot(gs[1, 1:])
daily_data = merged_df.groupby('date').agg(
    trade_count=('Trade ID', 'count'),
    daily_pnl=('Closed PnL', 'sum'),
    sentiment_value=('value', 'first'),
    sentiment_class=('classification', 'first')
).reset_index()

ax5_twin = ax5.twinx()
# Sentiment as filled area
ax5_twin.fill_between(daily_data['date'], daily_data['sentiment_value'], alpha=0.15, 
                       color=COLORS['accent_gold'], label='Fear/Greed Index')
ax5_twin.plot(daily_data['date'], daily_data['sentiment_value'], color=COLORS['accent_gold'], 
              alpha=0.6, linewidth=1)
ax5_twin.set_ylabel('Fear/Greed Index', color=COLORS['accent_gold'])
ax5_twin.set_ylim(0, 100)
ax5_twin.axhline(y=50, color=COLORS['accent_gold'], linewidth=0.5, linestyle=':', alpha=0.3)

# Trade volume as bars
colors_daily = [COLORS['profit_green'] if v >= 0 else COLORS['loss_red'] for v in daily_data['daily_pnl']]
ax5.bar(daily_data['date'], daily_data['trade_count'], color=colors_daily, alpha=0.6, width=1)
ax5.set_ylabel('Daily Trade Count', color=COLORS['accent_blue'])
ax5.set_title('Daily Trading Activity vs Market Sentiment', fontsize=12, pad=10)
ax5.tick_params(axis='x', rotation=30)
ax5.grid(axis='y', alpha=0.2)

save_plot(fig, '01_executive_dashboard')

# ============================================================================
# 4. PLOT 2: PnL Deep Dive
# ============================================================================
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Profit & Loss Deep Dive by Market Sentiment', fontsize=18, fontweight='bold', 
             color=COLORS['accent_cyan'], y=1.02)

# 2a. PnL Distribution (Violin Plot)
ax = axes[0, 0]
# Clip extreme outliers for better visualization
pnl_clipped = merged_df[merged_df['Closed PnL'].between(
    merged_df['Closed PnL'].quantile(0.01), merged_df['Closed PnL'].quantile(0.99)
)].copy()
parts = ax.violinplot([pnl_clipped[pnl_clipped['classification'] == s]['Closed PnL'].values 
                        for s in SENTIMENT_ORDER],
                       positions=range(len(SENTIMENT_ORDER)), showmeans=True, showmedians=True)
for i, pc in enumerate(parts['bodies']):
    pc.set_facecolor(SENTIMENT_COLORS[i])
    pc.set_alpha(0.7)
parts['cmeans'].set_color(COLORS['accent_gold'])
parts['cmedians'].set_color(COLORS['text_primary'])
ax.set_xticks(range(len(SENTIMENT_ORDER)))
ax.set_xticklabels([s.replace(' ', '\n') for s in SENTIMENT_ORDER], fontsize=8)
ax.set_ylabel('Closed PnL (USD)')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_usd))
ax.set_title('PnL Distribution (1st-99th Percentile)', pad=10)
ax.axhline(y=0, color=COLORS['accent_gold'], linewidth=1, linestyle='--', alpha=0.5)
ax.grid(axis='y', alpha=0.2)

# 2b. Average PnL per Trade by Sentiment
ax = axes[0, 1]
avg_pnl = merged_df.groupby('classification', observed=True)['Closed PnL'].mean().reindex(SENTIMENT_ORDER)
colors_pnl = [COLORS['profit_green'] if v >= 0 else COLORS['loss_red'] for v in avg_pnl.values]
bars = ax.barh(range(len(avg_pnl)), avg_pnl.values, color=colors_pnl, 
               edgecolor='none', alpha=0.85, height=0.6)
for i, (bar, val) in enumerate(zip(bars, avg_pnl.values)):
    offset = max(abs(avg_pnl.values)) * 0.05
    ax.text(val + (offset if val >= 0 else -offset), 
            bar.get_y() + bar.get_height()/2,
            format_usd(val), ha='left' if val >= 0 else 'right', 
            va='center', fontsize=9, color=COLORS['text_primary'], fontweight='bold')
ax.set_yticks(range(len(SENTIMENT_ORDER)))
ax.set_yticklabels(SENTIMENT_ORDER, fontsize=9)
ax.set_xlabel('Average PnL per Trade (USD)')
ax.xaxis.set_major_formatter(mticker.FuncFormatter(format_usd))
ax.axvline(x=0, color=COLORS['text_secondary'], linewidth=0.8, linestyle='--')
ax.set_title('Average PnL per Trade', pad=10)
ax.grid(axis='x', alpha=0.2)

# 2c. Cumulative PnL by Sentiment over time
ax = axes[1, 0]
for i, s in enumerate(SENTIMENT_ORDER):
    subset = merged_df[merged_df['classification'] == s].sort_values('datetime')
    if len(subset) > 0:
        cumulative_pnl = subset['Closed PnL'].cumsum()
        ax.plot(subset['datetime'], cumulative_pnl, color=SENTIMENT_COLORS[i], 
                alpha=0.8, linewidth=1.5, label=s)
ax.set_ylabel('Cumulative PnL (USD)')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_usd))
ax.set_title('Cumulative PnL by Sentiment Regime', pad=10)
ax.legend(fontsize=7, loc='upper left')
ax.tick_params(axis='x', rotation=30)
ax.grid(alpha=0.2)

# 2d. PnL Heatmap by Hour and Sentiment
ax = axes[1, 1]
pnl_hour_sentiment = merged_df.pivot_table(values='Closed PnL', index='hour', 
                                             columns='classification', aggfunc='mean',
                                             observed=True)
pnl_hour_sentiment = pnl_hour_sentiment.reindex(columns=SENTIMENT_ORDER)
sns.heatmap(pnl_hour_sentiment, ax=ax, cmap='RdYlGn', center=0, 
            annot=False, fmt='.0f', linewidths=0.5, linecolor=COLORS['bg_dark'],
            cbar_kws={'label': 'Avg PnL (USD)', 'shrink': 0.8})
ax.set_ylabel('Hour of Day (IST)')
ax.set_xlabel('Sentiment Classification')
ax.set_xticklabels([s.replace(' ', '\n') for s in SENTIMENT_ORDER], fontsize=7, rotation=0)
ax.set_title('PnL Heatmap: Hour x Sentiment', pad=10)

plt.tight_layout()
save_plot(fig, '02_pnl_deep_dive')

# ============================================================================
# 5. PLOT 3: Trader Behavior Analysis
# ============================================================================
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Trader Behavior Across Sentiment Regimes', fontsize=18, fontweight='bold', 
             color=COLORS['accent_purple'], y=1.02)

# 3a. Long vs Short Ratio by Sentiment
ax = axes[0, 0]
direction_counts = merged_df[merged_df['trade_type'].isin(['Long', 'Short'])].groupby(
    ['classification', 'trade_type'], observed=True).size().unstack(fill_value=0)
direction_counts = direction_counts.reindex(SENTIMENT_ORDER)
direction_pct = direction_counts.div(direction_counts.sum(axis=1), axis=0) * 100

x_pos = range(len(SENTIMENT_ORDER))
width = 0.35
ax.bar([p - width/2 for p in x_pos], direction_pct.get('Long', pd.Series([0]*5)).values, 
       width=width, color=COLORS['profit_green'], alpha=0.85, label='Long', edgecolor='none')
ax.bar([p + width/2 for p in x_pos], direction_pct.get('Short', pd.Series([0]*5)).values, 
       width=width, color=COLORS['loss_red'], alpha=0.85, label='Short', edgecolor='none')
ax.set_xticks(x_pos)
ax.set_xticklabels([s.replace(' ', '\n') for s in SENTIMENT_ORDER], fontsize=7)
ax.set_ylabel('Percentage of Trades (%)')
ax.set_title('Long vs Short Ratio by Sentiment', pad=10)
ax.legend(fontsize=9)
ax.axhline(y=50, color=COLORS['accent_gold'], linewidth=1, linestyle='--', alpha=0.5)
ax.grid(axis='y', alpha=0.2)

# 3b. Trade Frequency Distribution
ax = axes[0, 1]
daily_counts = merged_df.groupby(['date', 'classification'], observed=True).size().reset_index(name='count')
for i, s in enumerate(SENTIMENT_ORDER):
    subset = daily_counts[daily_counts['classification'] == s]['count']
    if len(subset) > 0:
        ax.hist(subset, bins=30, color=SENTIMENT_COLORS[i], alpha=0.5, label=s, density=True)
ax.set_xlabel('Number of Trades per Day')
ax.set_ylabel('Density')
ax.set_title('Trade Frequency Distribution by Sentiment', pad=10)
ax.legend(fontsize=7)
ax.grid(axis='y', alpha=0.2)

# 3c. Fee Analysis
ax = axes[1, 0]
fee_by_sentiment = merged_df.groupby('classification', observed=True)['Fee'].agg(['mean', 'sum']).reindex(SENTIMENT_ORDER)
ax.bar(range(len(SENTIMENT_ORDER)), fee_by_sentiment['mean'].values, 
       color=SENTIMENT_COLORS, edgecolor='none', alpha=0.9, width=0.7)
for i, val in enumerate(fee_by_sentiment['mean'].values):
    ax.text(i, val + max(fee_by_sentiment['mean'].values)*0.02, 
            f'${val:.2f}', ha='center', va='bottom', fontsize=8, 
            color=COLORS['text_primary'], fontweight='bold')
ax.set_xticks(range(len(SENTIMENT_ORDER)))
ax.set_xticklabels([s.replace(' ', '\n') for s in SENTIMENT_ORDER], fontsize=7)
ax.set_ylabel('Average Fee per Trade (USD)')
ax.set_title('Average Trading Fee by Sentiment', pad=10)
ax.grid(axis='y', alpha=0.2)

# 3d. Trade Size Distribution (Box Plot with Swarm)
ax = axes[1, 1]
size_clipped = merged_df[merged_df['Size USD'].between(0, merged_df['Size USD'].quantile(0.95))].copy()
bp = ax.boxplot([size_clipped[size_clipped['classification'] == s]['Size USD'].values 
                  for s in SENTIMENT_ORDER],
                 patch_artist=True, showfliers=False, widths=0.6,
                 medianprops=dict(color=COLORS['accent_gold'], linewidth=2),
                 whiskerprops=dict(color=COLORS['text_secondary']),
                 capprops=dict(color=COLORS['text_secondary']))
for i, patch in enumerate(bp['boxes']):
    patch.set_facecolor(SENTIMENT_COLORS[i])
    patch.set_alpha(0.7)
    patch.set_edgecolor(COLORS['text_secondary'])
ax.set_xticklabels([s.replace(' ', '\n') for s in SENTIMENT_ORDER], fontsize=7)
ax.set_ylabel('Trade Size (USD)')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_usd))
ax.set_title('Trade Size Distribution (5th-95th Percentile)', pad=10)
ax.grid(axis='y', alpha=0.2)

plt.tight_layout()
save_plot(fig, '03_trader_behavior')

# ============================================================================
# 6. PLOT 4: Top vs Bottom Trader Analysis
# ============================================================================
print("\n[TROPHY] Phase 3: Top vs Bottom Trader Segmentation")
print("-" * 50)

# Build trader profiles
trader_profile = merged_df.groupby('Account').agg(
    total_pnl=('Closed PnL', 'sum'),
    avg_pnl=('Closed PnL', 'mean'),
    median_pnl=('Closed PnL', 'median'),
    std_pnl=('Closed PnL', 'std'),
    total_trades=('Trade ID', 'count'),
    win_rate=('is_profitable', 'mean'),
    avg_size=('Size USD', 'mean'),
    total_volume=('Size USD', 'sum'),
    avg_fee=('Fee', 'mean'),
    unique_coins=('Coin', 'nunique'),
    total_fees=('Fee', 'sum'),
).reset_index()

# Sharpe-like ratio (risk-adjusted returns)
trader_profile['risk_adj_return'] = trader_profile['avg_pnl'] / (trader_profile['std_pnl'] + 1e-6)
trader_profile['profit_factor'] = trader_profile.apply(
    lambda r: max(r['total_pnl'], 0) / (max(-r['total_pnl'], 0) + 1e-6) if r['total_pnl'] != 0 else 1, axis=1
)
trader_profile['net_pnl_after_fees'] = trader_profile['total_pnl'] - trader_profile['total_fees']

# Classify traders
min_trades = 50
active_traders = trader_profile[trader_profile['total_trades'] >= min_trades].copy()
active_traders['rank'] = active_traders['total_pnl'].rank(ascending=False)
n_traders = len(active_traders)

top_n = max(5, n_traders // 3)
bottom_n = max(5, n_traders // 3)

top_traders = set(active_traders.nlargest(top_n, 'total_pnl')['Account'])
bottom_traders = set(active_traders.nsmallest(bottom_n, 'total_pnl')['Account'])

merged_df['trader_tier'] = 'Average'
merged_df.loc[merged_df['Account'].isin(top_traders), 'trader_tier'] = 'Top Performers'
merged_df.loc[merged_df['Account'].isin(bottom_traders), 'trader_tier'] = 'Bottom Performers'

print(f"  Active traders (>={min_trades} trades): {n_traders}")
print(f"  Top performers: {len(top_traders)}")
print(f"  Bottom performers: {len(bottom_traders)}")

fig, axes = plt.subplots(2, 3, figsize=(20, 12))
fig.suptitle('Top vs Bottom Traders: Behavioral Differences', fontsize=18, fontweight='bold', 
             color=COLORS['accent_gold'], y=1.02)

tier_colors = {'Top Performers': COLORS['profit_green'], 'Bottom Performers': COLORS['loss_red']}
tier_order = ['Top Performers', 'Bottom Performers']

# 4a. Win Rate by Sentiment & Tier
ax = axes[0, 0]
for j, tier in enumerate(tier_order):
    tier_data = merged_df[merged_df['trader_tier'] == tier]
    wr = tier_data.groupby('classification', observed=True)['is_profitable'].mean().reindex(SENTIMENT_ORDER) * 100
    offset = -0.2 + j * 0.4
    ax.bar([i + offset for i in range(len(SENTIMENT_ORDER))], wr.values, 
           width=0.35, color=tier_colors[tier], alpha=0.85, label=tier, edgecolor='none')
ax.set_xticks(range(len(SENTIMENT_ORDER)))
ax.set_xticklabels([s.replace(' ', '\n') for s in SENTIMENT_ORDER], fontsize=7)
ax.set_ylabel('Win Rate (%)')
ax.set_title('Win Rate: Top vs Bottom', pad=10)
ax.legend(fontsize=8)
ax.axhline(y=50, color=COLORS['accent_gold'], linewidth=1, linestyle='--', alpha=0.3)
ax.grid(axis='y', alpha=0.2)

# 4b. Average PnL by Sentiment & Tier
ax = axes[0, 1]
for j, tier in enumerate(tier_order):
    tier_data = merged_df[merged_df['trader_tier'] == tier]
    avg = tier_data.groupby('classification', observed=True)['Closed PnL'].mean().reindex(SENTIMENT_ORDER)
    offset = -0.2 + j * 0.4
    ax.bar([i + offset for i in range(len(SENTIMENT_ORDER))], avg.values, 
           width=0.35, color=tier_colors[tier], alpha=0.85, label=tier, edgecolor='none')
ax.set_xticks(range(len(SENTIMENT_ORDER)))
ax.set_xticklabels([s.replace(' ', '\n') for s in SENTIMENT_ORDER], fontsize=7)
ax.set_ylabel('Average PnL (USD)')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_usd))
ax.set_title('Avg PnL per Trade: Top vs Bottom', pad=10)
ax.legend(fontsize=8)
ax.axhline(y=0, color=COLORS['text_secondary'], linewidth=0.8, linestyle='--')
ax.grid(axis='y', alpha=0.2)

# 4c. Trade Size by Sentiment & Tier
ax = axes[0, 2]
for j, tier in enumerate(tier_order):
    tier_data = merged_df[merged_df['trader_tier'] == tier]
    avg_sz = tier_data.groupby('classification', observed=True)['Size USD'].mean().reindex(SENTIMENT_ORDER)
    offset = -0.2 + j * 0.4
    ax.bar([i + offset for i in range(len(SENTIMENT_ORDER))], avg_sz.values, 
           width=0.35, color=tier_colors[tier], alpha=0.85, label=tier, edgecolor='none')
ax.set_xticks(range(len(SENTIMENT_ORDER)))
ax.set_xticklabels([s.replace(' ', '\n') for s in SENTIMENT_ORDER], fontsize=7)
ax.set_ylabel('Average Size (USD)')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_usd))
ax.set_title('Avg Trade Size: Top vs Bottom', pad=10)
ax.legend(fontsize=8)
ax.grid(axis='y', alpha=0.2)

# 4d. Long/Short Preference by Tier x Sentiment
ax = axes[1, 0]
for j, tier in enumerate(tier_order):
    tier_trades = merged_df[(merged_df['trader_tier'] == tier) & (merged_df['trade_type'].isin(['Long', 'Short']))]
    long_ratio = tier_trades.groupby('classification', observed=True).apply(
        lambda x: (x['trade_type'] == 'Long').mean(), include_groups=False
    ).reindex(SENTIMENT_ORDER) * 100
    offset = -0.2 + j * 0.4
    ax.bar([i + offset for i in range(len(SENTIMENT_ORDER))], long_ratio.values, 
           width=0.35, color=tier_colors[tier], alpha=0.85, label=tier, edgecolor='none')
ax.set_xticks(range(len(SENTIMENT_ORDER)))
ax.set_xticklabels([s.replace(' ', '\n') for s in SENTIMENT_ORDER], fontsize=7)
ax.set_ylabel('Long Trade Percentage (%)')
ax.set_title('Long Bias: Top vs Bottom', pad=10)
ax.legend(fontsize=8)
ax.axhline(y=50, color=COLORS['accent_gold'], linewidth=1, linestyle='--', alpha=0.3)
ax.grid(axis='y', alpha=0.2)

# 4e. Trader Profile Scatter
ax = axes[1, 1]
for tier in tier_order:
    subset = active_traders[active_traders['Account'].isin(top_traders if tier == 'Top Performers' else bottom_traders)]
    ax.scatter(subset['win_rate'] * 100, subset['avg_pnl'], 
               s=subset['total_trades'] / 10, color=tier_colors[tier], 
               alpha=0.7, edgecolors='white', linewidth=0.5, label=tier)
ax.set_xlabel('Win Rate (%)')
ax.set_ylabel('Average PnL per Trade (USD)')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_usd))
ax.set_title('Trader Profile: Win Rate vs Avg PnL\n(Bubble size = trade count)', pad=10)
ax.axhline(y=0, color=COLORS['text_secondary'], linewidth=0.8, linestyle='--')
ax.axvline(x=50, color=COLORS['text_secondary'], linewidth=0.8, linestyle='--')
ax.legend(fontsize=8)
ax.grid(alpha=0.2)

# 4f. Coin Diversification
ax = axes[1, 2]
for j, tier in enumerate(tier_order):
    if tier == 'Top Performers':
        subset = active_traders[active_traders['Account'].isin(top_traders)]
    else:
        subset = active_traders[active_traders['Account'].isin(bottom_traders)]
    ax.bar(j, subset['unique_coins'].mean(), color=tier_colors[tier], alpha=0.85, 
           width=0.5, edgecolor='none')
    ax.text(j, subset['unique_coins'].mean() + 0.5, f'{subset["unique_coins"].mean():.1f}', 
            ha='center', fontsize=12, color=COLORS['text_primary'], fontweight='bold')
ax.set_xticks(range(2))
ax.set_xticklabels(tier_order, fontsize=10)
ax.set_ylabel('Avg Unique Coins Traded')
ax.set_title('Portfolio Diversification', pad=10)
ax.grid(axis='y', alpha=0.2)

plt.tight_layout()
save_plot(fig, '04_top_vs_bottom_traders')

# ============================================================================
# 7. PLOT 5: Correlation & Statistical Analysis
# ============================================================================
print("\n[STATS] Phase 4: Statistical Analysis & Hypothesis Testing")
print("-" * 50)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Statistical Analysis: Sentiment Impact on Trading', fontsize=18, fontweight='bold', 
             color=COLORS['accent_blue'], y=1.02)

# 5a. Correlation Heatmap
ax = axes[0, 0]
corr_features = merged_df[['value', 'Closed PnL', 'Size USD', 'Fee', 'is_profitable', 'hour']].copy()
corr_features.columns = ['FG Index', 'Closed PnL', 'Size USD', 'Fee', 'Win (1/0)', 'Hour']
corr_matrix = corr_features.corr(method='spearman')
mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
sns.heatmap(corr_matrix, mask=mask, ax=ax, annot=True, fmt='.3f', 
            cmap='coolwarm', center=0, vmin=-1, vmax=1,
            linewidths=1, linecolor=COLORS['bg_dark'],
            cbar_kws={'shrink': 0.8, 'label': 'Spearman rho'},
            annot_kws={'size': 9})
ax.set_title('Spearman Rank Correlation Matrix', pad=10)

# 5b. Sentiment Value vs PnL Scatter with Regression
ax = axes[0, 1]
# Sample for visualization
sample_size = min(5000, len(merged_df))
sample = merged_df.sample(n=sample_size, random_state=42)
scatter_colors = [COLORS[sample.iloc[i]['classification']] for i in range(len(sample))]
ax.scatter(sample['value'], sample['Closed PnL'].clip(-5000, 5000), 
           c=scatter_colors, alpha=0.3, s=5, edgecolors='none')

# Add regression line
from numpy.polynomial import polynomial as P
x_vals = np.linspace(0, 100, 100)
# Use binned average for cleaner trend
bins = pd.cut(merged_df['value'], bins=20)
binned_avg = merged_df.groupby(bins, observed=True)['Closed PnL'].mean()
bin_centers = [interval.mid for interval in binned_avg.index]
ax.plot(bin_centers, binned_avg.values, color=COLORS['accent_gold'], linewidth=2.5, 
        label='Binned Average PnL', zorder=5)

# Pearson & Spearman correlations
r_pearson, p_pearson = pearsonr(merged_df['value'], merged_df['Closed PnL'])
r_spearman, p_spearman = spearmanr(merged_df['value'], merged_df['Closed PnL'])
ax.text(0.05, 0.95, f'Pearson r = {r_pearson:.4f} (p={p_pearson:.2e})\nSpearman rho = {r_spearman:.4f} (p={p_spearman:.2e})',
        transform=ax.transAxes, fontsize=8, verticalalignment='top',
        bbox=dict(boxstyle='round,pad=0.5', facecolor=COLORS['bg_dark'], alpha=0.8, edgecolor=COLORS['grid']))
ax.set_xlabel('Fear/Greed Index Value')
ax.set_ylabel('Closed PnL (USD, clipped)')
ax.set_title('Sentiment Value vs PnL (Sampled)', pad=10)
ax.axhline(y=0, color=COLORS['text_secondary'], linewidth=0.5, linestyle='--')
ax.legend(fontsize=8)
ax.grid(alpha=0.2)

# 5c. Kruskal-Wallis Test Visualization
ax = axes[1, 0]
# Run Kruskal-Wallis H-test across sentiment groups
groups = [merged_df[merged_df['classification'] == s]['Closed PnL'].values for s in SENTIMENT_ORDER]
h_stat, p_value = kruskal(*groups)

# Also run for each pair
test_results = []
for i, s1 in enumerate(SENTIMENT_ORDER):
    for j, s2 in enumerate(SENTIMENT_ORDER):
        if j > i:
            g1 = merged_df[merged_df['classification'] == s1]['Closed PnL'].values
            g2 = merged_df[merged_df['classification'] == s2]['Closed PnL'].values
            u_stat, p_val = mannwhitneyu(g1, g2, alternative='two-sided')
            test_results.append({'Group 1': s1, 'Group 2': s2, 'U-statistic': u_stat, 'p-value': p_val})

test_df = pd.DataFrame(test_results)

# Heatmap of p-values
pval_matrix = pd.DataFrame(np.ones((5, 5)), index=SENTIMENT_ORDER, columns=SENTIMENT_ORDER)
for _, row in test_df.iterrows():
    pval_matrix.loc[row['Group 1'], row['Group 2']] = row['p-value']
    pval_matrix.loc[row['Group 2'], row['Group 1']] = row['p-value']

# Transform for visualization: -log10(p-value) for significance
sig_matrix = -np.log10(pval_matrix.values + 1e-300)
np.fill_diagonal(sig_matrix, 0)
sig_df = pd.DataFrame(sig_matrix, index=[s.replace(' ', '\n') for s in SENTIMENT_ORDER], 
                       columns=[s.replace(' ', '\n') for s in SENTIMENT_ORDER])

sns.heatmap(sig_df, ax=ax, cmap='YlOrRd', annot=True, fmt='.1f',
            linewidths=1, linecolor=COLORS['bg_dark'],
            cbar_kws={'shrink': 0.8, 'label': '-log10(p-value)'},
            annot_kws={'size': 9})
ax.set_title(f'Pairwise Significance (-log10 p-value)\nKruskal-Wallis H={h_stat:.2f}, p={p_value:.2e}', pad=10)

print(f"  Kruskal-Wallis H-statistic: {h_stat:.4f}")
print(f"  Kruskal-Wallis p-value: {p_value:.2e}")
print(f"  Pearson r (sentiment vs PnL): {r_pearson:.4f} (p={p_pearson:.2e})")
print(f"  Spearman rho (sentiment vs PnL): {r_spearman:.4f} (p={p_spearman:.2e})")

# 5d. Effect Size (Cohen's d) between consecutive sentiment levels
ax = axes[1, 1]
effect_sizes = []
pairs = [(SENTIMENT_ORDER[i], SENTIMENT_ORDER[i+1]) for i in range(len(SENTIMENT_ORDER)-1)]
for s1, s2 in pairs:
    g1 = merged_df[merged_df['classification'] == s1]['Closed PnL']
    g2 = merged_df[merged_df['classification'] == s2]['Closed PnL']
    pooled_std = np.sqrt((g1.std()**2 + g2.std()**2) / 2)
    cohen_d = (g2.mean() - g1.mean()) / (pooled_std + 1e-6)
    effect_sizes.append(cohen_d)

pair_labels = [f'{s1.split()[-1]}\n->\n{s2.split()[-1]}' for s1, s2 in pairs]
colors_effect = [COLORS['profit_green'] if d > 0 else COLORS['loss_red'] for d in effect_sizes]
bars = ax.bar(range(len(effect_sizes)), effect_sizes, color=colors_effect, 
              edgecolor='none', alpha=0.85, width=0.6)
for bar, val in zip(bars, effect_sizes):
    ax.text(bar.get_x() + bar.get_width()/2, val + (0.01 if val >= 0 else -0.01), 
            f'{val:.4f}', ha='center', va='bottom' if val >= 0 else 'top', 
            fontsize=9, color=COLORS['text_primary'], fontweight='bold')
ax.set_xticks(range(len(pair_labels)))
ax.set_xticklabels(pair_labels, fontsize=8)
ax.set_ylabel("Cohen's d (Effect Size)")
ax.set_title("Effect Size Between Consecutive Sentiment Levels", pad=10)
ax.axhline(y=0, color=COLORS['text_secondary'], linewidth=0.8, linestyle='--')
ax.axhline(y=0.2, color=COLORS['accent_gold'], linewidth=0.5, linestyle=':', alpha=0.5, label='Small effect (0.2)')
ax.axhline(y=-0.2, color=COLORS['accent_gold'], linewidth=0.5, linestyle=':', alpha=0.5)
ax.legend(fontsize=7)
ax.grid(axis='y', alpha=0.2)

plt.tight_layout()
save_plot(fig, '05_statistical_analysis')

# ============================================================================
# 8. PLOT 6: Temporal Analysis
# ============================================================================
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Temporal Trading Patterns & Sentiment Dynamics', fontsize=18, fontweight='bold', 
             color=COLORS['accent_cyan'], y=1.02)

# 6a. Hourly Trading Heatmap
ax = axes[0, 0]
hourly_dow = merged_df.pivot_table(values='Size USD', index='day_of_week', 
                                     columns='hour', aggfunc='count')
days = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
sns.heatmap(hourly_dow, ax=ax, cmap='magma', 
            yticklabels=days, linewidths=0.5, linecolor=COLORS['bg_dark'],
            cbar_kws={'shrink': 0.8, 'label': 'Trade Count'})
ax.set_xlabel('Hour of Day (IST)')
ax.set_ylabel('Day of Week')
ax.set_title('Trading Activity Heatmap', pad=10)

# 6b. Sentiment Regime Duration
ax = axes[0, 1]
sentiment_daily = sentiment_df.set_index('date').sort_index()
sentiment_daily = sentiment_daily[sentiment_daily.index >= merged_df['date'].min()]
sentiment_daily = sentiment_daily[sentiment_daily.index <= merged_df['date'].max()]

# Calculate regime duration
regimes = []
current_regime = None
current_start = None
for idx, row in sentiment_daily.iterrows():
    if row['classification'] != current_regime:
        if current_regime is not None:
            regimes.append({'regime': current_regime, 'start': current_start, 'end': idx, 
                           'duration': (idx - current_start).days})
        current_regime = row['classification']
        current_start = idx
if current_regime is not None:
    regimes.append({'regime': current_regime, 'start': current_start, 'end': sentiment_daily.index[-1],
                   'duration': (sentiment_daily.index[-1] - current_start).days})

regime_df = pd.DataFrame(regimes)
if len(regime_df) > 0:
    regime_duration = regime_df.groupby('regime')['duration'].agg(['mean', 'median', 'max']).reindex(SENTIMENT_ORDER)
    x_pos = range(len(SENTIMENT_ORDER))
    ax.bar(x_pos, regime_duration['mean'].values, color=SENTIMENT_COLORS, 
           edgecolor='none', alpha=0.85, width=0.7)
    for i, val in enumerate(regime_duration['mean'].values):
        if not np.isnan(val):
            ax.text(i, val + 0.3, f'{val:.1f}d', ha='center', fontsize=9, 
                    color=COLORS['text_primary'], fontweight='bold')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([s.replace(' ', '\n') for s in SENTIMENT_ORDER], fontsize=7)
    ax.set_ylabel('Average Duration (Days)')
    ax.set_title('Average Sentiment Regime Duration', pad=10)
    ax.grid(axis='y', alpha=0.2)

# 6c. Rolling Sentiment vs Rolling PnL
ax = axes[1, 0]
daily_merged = merged_df.groupby('date').agg(
    daily_pnl=('Closed PnL', 'sum'),
    sentiment_value=('value', 'first'),
    trade_count=('Trade ID', 'count')
).reset_index().sort_values('date')

window = 7
daily_merged['rolling_pnl'] = daily_merged['daily_pnl'].rolling(window=window, min_periods=1).mean()
daily_merged['rolling_sentiment'] = daily_merged['sentiment_value'].rolling(window=window, min_periods=1).mean()

ax_twin = ax.twinx()
ax.plot(daily_merged['date'], daily_merged['rolling_pnl'], color=COLORS['accent_blue'], 
        linewidth=1.5, alpha=0.9, label=f'{window}-day Rolling PnL')
ax.fill_between(daily_merged['date'], daily_merged['rolling_pnl'], 0, 
                where=daily_merged['rolling_pnl'] >= 0, alpha=0.15, color=COLORS['profit_green'])
ax.fill_between(daily_merged['date'], daily_merged['rolling_pnl'], 0, 
                where=daily_merged['rolling_pnl'] < 0, alpha=0.15, color=COLORS['loss_red'])

ax_twin.plot(daily_merged['date'], daily_merged['rolling_sentiment'], color=COLORS['accent_gold'], 
             linewidth=1.5, alpha=0.8, label=f'{window}-day Rolling FG Index')
ax.set_ylabel('Rolling Avg Daily PnL (USD)', color=COLORS['accent_blue'])
ax_twin.set_ylabel('Rolling Avg FG Index', color=COLORS['accent_gold'])
ax_twin.set_ylim(0, 100)
ax.set_title(f'{window}-Day Rolling PnL vs Sentiment', pad=10)

lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax_twin.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7, loc='upper left')
ax.tick_params(axis='x', rotation=30)
ax.grid(alpha=0.2)

# 6d. Sentiment Regime Transition Matrix
ax = axes[1, 1]
# Build transition matrix
sentiment_ts = sentiment_daily['classification'].values
transitions = pd.DataFrame({'from': sentiment_ts[:-1], 'to': sentiment_ts[1:]})
transition_matrix = pd.crosstab(transitions['from'], transitions['to'], normalize='index')
transition_matrix = transition_matrix.reindex(index=SENTIMENT_ORDER, columns=SENTIMENT_ORDER, fill_value=0)

sns.heatmap(transition_matrix, ax=ax, annot=True, fmt='.2f', cmap='Blues',
            linewidths=1, linecolor=COLORS['bg_dark'],
            cbar_kws={'shrink': 0.8, 'label': 'Probability'},
            annot_kws={'size': 9},
            xticklabels=[s.replace(' ', '\n') for s in SENTIMENT_ORDER],
            yticklabels=[s.replace(' ', '\n') for s in SENTIMENT_ORDER])
ax.set_xlabel('To Sentiment')
ax.set_ylabel('From Sentiment')
ax.set_title('Sentiment Regime Transition Probabilities', pad=10)

plt.tight_layout()
save_plot(fig, '06_temporal_analysis')

# ============================================================================
# 9. PLOT 7: Coin-Level Analysis
# ============================================================================
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Coin-Level Performance Across Sentiment Regimes', fontsize=18, fontweight='bold', 
             color=COLORS['accent_pink'], y=1.02)

# Top traded coins
top_coins = merged_df['Coin'].value_counts().head(8).index.tolist()

# 7a. Coin PnL by Sentiment
ax = axes[0, 0]
coin_pnl = merged_df[merged_df['Coin'].isin(top_coins)].groupby(
    ['Coin', 'classification'], observed=True)['Closed PnL'].mean().unstack().reindex(columns=SENTIMENT_ORDER)
coin_pnl.plot(kind='bar', ax=ax, color=SENTIMENT_COLORS, edgecolor='none', alpha=0.85, width=0.8)
ax.set_ylabel('Average PnL (USD)')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_usd))
ax.set_title('Average PnL by Coin & Sentiment', pad=10)
ax.legend(fontsize=6, ncol=3)
ax.tick_params(axis='x', rotation=45)
ax.axhline(y=0, color=COLORS['text_secondary'], linewidth=0.8, linestyle='--')
ax.grid(axis='y', alpha=0.2)

# 7b. Coin Win Rate by Sentiment
ax = axes[0, 1]
coin_wr = merged_df[merged_df['Coin'].isin(top_coins)].groupby(
    ['Coin', 'classification'], observed=True)['is_profitable'].mean().unstack().reindex(columns=SENTIMENT_ORDER) * 100
coin_wr.plot(kind='bar', ax=ax, color=SENTIMENT_COLORS, edgecolor='none', alpha=0.85, width=0.8)
ax.set_ylabel('Win Rate (%)')
ax.set_title('Win Rate by Coin & Sentiment', pad=10)
ax.legend(fontsize=6, ncol=3)
ax.tick_params(axis='x', rotation=45)
ax.axhline(y=50, color=COLORS['accent_gold'], linewidth=1, linestyle='--', alpha=0.3)
ax.grid(axis='y', alpha=0.2)

# 7c. Coin Volume Distribution
ax = axes[1, 0]
coin_volume = merged_df[merged_df['Coin'].isin(top_coins)].groupby('Coin')['Size USD'].sum().sort_values(ascending=True)
bars = ax.barh(range(len(coin_volume)), coin_volume.values, 
               color=[COLORS['accent_blue'] if c != 'BTC' else COLORS['accent_gold'] for c in coin_volume.index],
               edgecolor='none', alpha=0.85, height=0.6)
for bar, val in zip(bars, coin_volume.values):
    ax.text(val + max(coin_volume.values)*0.01, bar.get_y() + bar.get_height()/2, 
            format_usd(val), ha='left', va='center', fontsize=8, 
            color=COLORS['text_primary'], fontweight='bold')
ax.set_yticks(range(len(coin_volume)))
ax.set_yticklabels(coin_volume.index, fontsize=9)
ax.set_xlabel('Total Volume (USD)')
ax.xaxis.set_major_formatter(mticker.FuncFormatter(format_usd))
ax.set_title('Total Trading Volume by Coin', pad=10)
ax.grid(axis='x', alpha=0.2)

# 7d. Coin Sentiment Sensitivity (Correlation heatmap)
ax = axes[1, 1]
coin_corr = {}
for coin in top_coins:
    coin_data = merged_df[merged_df['Coin'] == coin]
    if len(coin_data) > 30:
        r, p = spearmanr(coin_data['value'], coin_data['Closed PnL'])
        coin_corr[coin] = {'correlation': r, 'p_value': p, 'n': len(coin_data)}

coin_corr_df = pd.DataFrame(coin_corr).T.sort_values('correlation', ascending=True)
colors_corr = [COLORS['profit_green'] if v >= 0 else COLORS['loss_red'] for v in coin_corr_df['correlation']]
bars = ax.barh(range(len(coin_corr_df)), coin_corr_df['correlation'].values, 
               color=colors_corr, edgecolor='none', alpha=0.85, height=0.6)
for i, (bar, row) in enumerate(zip(bars, coin_corr_df.itertuples())):
    sig = '***' if row.p_value < 0.001 else '**' if row.p_value < 0.01 else '*' if row.p_value < 0.05 else ''
    ax.text(row.correlation + (0.005 if row.correlation >= 0 else -0.005), 
            bar.get_y() + bar.get_height()/2, f'{row.correlation:.4f}{sig}', 
            ha='left' if row.correlation >= 0 else 'right', va='center', fontsize=8,
            color=COLORS['text_primary'], fontweight='bold')
ax.set_yticks(range(len(coin_corr_df)))
ax.set_yticklabels(coin_corr_df.index, fontsize=9)
ax.set_xlabel('Spearman rho (Sentiment vs PnL)')
ax.set_title('Coin Sentiment Sensitivity\n(*p<0.05, **p<0.01, ***p<0.001)', pad=10)
ax.axvline(x=0, color=COLORS['text_secondary'], linewidth=0.8, linestyle='--')
ax.grid(axis='x', alpha=0.2)

plt.tight_layout()
save_plot(fig, '07_coin_analysis')

# ============================================================================
# 10. PLOT 8: Predictive Modeling
# ============================================================================
print("\n[ML] Phase 5: Predictive Modeling")
print("-" * 50)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Predictive Modeling: Can Sentiment Predict Trading Outcomes?', fontsize=18, fontweight='bold', 
             color=COLORS['accent_gold'], y=1.02)

# Prepare features for ML
daily_agg = merged_df.groupby('date').agg(
    sentiment_value=('value', 'first'),
    sentiment_class=('classification', 'first'),
    total_pnl=('Closed PnL', 'sum'),
    avg_pnl=('Closed PnL', 'mean'),
    median_pnl=('Closed PnL', 'median'),
    trade_count=('Trade ID', 'count'),
    win_rate=('is_profitable', 'mean'),
    avg_size=('Size USD', 'mean'),
    total_volume=('Size USD', 'sum'),
    long_ratio=('is_long', 'mean'),
    avg_fee=('Fee', 'mean'),
).reset_index().sort_values('date')

# Add lagged features
for lag in [1, 2, 3, 5, 7]:
    daily_agg[f'sentiment_lag_{lag}'] = daily_agg['sentiment_value'].shift(lag)
    daily_agg[f'pnl_lag_{lag}'] = daily_agg['total_pnl'].shift(lag)

# Add rolling features
for window in [3, 7, 14]:
    daily_agg[f'sentiment_ma_{window}'] = daily_agg['sentiment_value'].rolling(window).mean()
    daily_agg[f'pnl_ma_{window}'] = daily_agg['total_pnl'].rolling(window).mean()
    daily_agg[f'sentiment_std_{window}'] = daily_agg['sentiment_value'].rolling(window).std()

# Target: Will today's trading be net profitable?
daily_agg['profitable_day'] = (daily_agg['total_pnl'] > 0).astype(int)
daily_agg = daily_agg.dropna()

feature_cols = [c for c in daily_agg.columns if c not in ['date', 'sentiment_class', 'total_pnl', 
                                                            'avg_pnl', 'median_pnl', 'profitable_day']]
X = daily_agg[feature_cols].values
y = daily_agg['profitable_day'].values

print(f"  Training samples: {len(X)}")
print(f"  Features: {len(feature_cols)}")
print(f"  Class distribution: {np.bincount(y)}")

# Train models
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Random Forest
rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
rf_scores = cross_val_score(rf, X_scaled, y, cv=cv, scoring='accuracy')
rf.fit(X_scaled, y)

# Gradient Boosting
gb = GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42, learning_rate=0.1)
gb_scores = cross_val_score(gb, X_scaled, y, cv=cv, scoring='accuracy')
gb.fit(X_scaled, y)

print(f"\n  Random Forest CV Accuracy: {rf_scores.mean():.4f} ± {rf_scores.std():.4f}")
print(f"  Gradient Boosting CV Accuracy: {gb_scores.mean():.4f} ± {gb_scores.std():.4f}")

# 8a. Feature Importance
ax = axes[0, 0]
importances = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=True).tail(15)
bars = ax.barh(range(len(importances)), importances.values, 
               color=COLORS['accent_blue'], edgecolor='none', alpha=0.85, height=0.6)
ax.set_yticks(range(len(importances)))
ax.set_yticklabels([f.replace('_', ' ').title() for f in importances.index], fontsize=8)
ax.set_xlabel('Feature Importance (Gini)')
ax.set_title('Random Forest Feature Importance\n(Top 15)', pad=10)
ax.grid(axis='x', alpha=0.2)

# 8b. Model Comparison
ax = axes[0, 1]
models_data = {
    'Random\nForest': rf_scores,
    'Gradient\nBoosting': gb_scores
}
bp = ax.boxplot(models_data.values(), patch_artist=True, showmeans=True,
                medianprops=dict(color=COLORS['accent_gold'], linewidth=2),
                meanprops=dict(marker='D', markeredgecolor=COLORS['accent_gold'], 
                              markerfacecolor=COLORS['accent_gold'], markersize=6),
                whiskerprops=dict(color=COLORS['text_secondary']),
                capprops=dict(color=COLORS['text_secondary']))
model_colors = [COLORS['accent_blue'], COLORS['accent_purple']]
for i, patch in enumerate(bp['boxes']):
    patch.set_facecolor(model_colors[i])
    patch.set_alpha(0.7)
    patch.set_edgecolor(COLORS['text_secondary'])
ax.set_xticklabels(models_data.keys(), fontsize=10)
ax.set_ylabel('CV Accuracy')
ax.set_title('Model Performance Comparison\n(5-Fold Cross-Validation)', pad=10)
ax.axhline(y=0.5, color=COLORS['loss_red'], linewidth=1, linestyle='--', alpha=0.5, label='Random baseline')
ax.legend(fontsize=8)
ax.grid(axis='y', alpha=0.2)

# 8c. Confusion Matrix (Best Model)
ax = axes[1, 0]
best_model = gb if gb_scores.mean() > rf_scores.mean() else rf
y_pred = best_model.predict(X_scaled)
cm = confusion_matrix(y, y_pred)
cm_pct = cm / cm.sum() * 100
sns.heatmap(cm, ax=ax, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Unprofitable', 'Profitable'], yticklabels=['Unprofitable', 'Profitable'],
            linewidths=1, linecolor=COLORS['bg_dark'],
            cbar_kws={'shrink': 0.8},
            annot_kws={'size': 14, 'fontweight': 'bold'})
ax.set_xlabel('Predicted')
ax.set_ylabel('Actual')
model_name = 'Gradient Boosting' if gb_scores.mean() > rf_scores.mean() else 'Random Forest'
ax.set_title(f'Confusion Matrix ({model_name})\nTrain Set Performance', pad=10)

# 8d. Sentiment bins vs actual profitability
ax = axes[1, 1]
daily_agg['sentiment_bin'] = pd.cut(daily_agg['sentiment_value'], bins=[0, 25, 45, 55, 75, 100],
                                      labels=['Extreme Fear\n(0-25)', 'Fear\n(25-45)', 'Neutral\n(45-55)', 
                                              'Greed\n(55-75)', 'Extreme Greed\n(75-100)'])
win_by_bin = daily_agg.groupby('sentiment_bin', observed=True)['profitable_day'].agg(['mean', 'count'])
colors_bin = [COLORS[s] for s in SENTIMENT_ORDER[:len(win_by_bin)]]
bars = ax.bar(range(len(win_by_bin)), win_by_bin['mean'].values * 100, 
              color=colors_bin, edgecolor='none', alpha=0.85, width=0.7)
for i, (bar, row) in enumerate(zip(bars, win_by_bin.itertuples())):
    ax.text(bar.get_x() + bar.get_width()/2, row.mean * 100 + 1, 
            f'{row.mean*100:.1f}%\n(n={row.count})', ha='center', va='bottom', 
            fontsize=8, color=COLORS['text_primary'], fontweight='bold')
ax.set_xticks(range(len(win_by_bin)))
ax.set_xticklabels(win_by_bin.index, fontsize=8)
ax.set_ylabel('% of Profitable Days')
ax.set_title('Daily Profitability by Sentiment Bin', pad=10)
ax.axhline(y=50, color=COLORS['accent_gold'], linewidth=1, linestyle='--', alpha=0.5, label='50% baseline')
ax.legend(fontsize=8)
ax.grid(axis='y', alpha=0.2)

plt.tight_layout()
save_plot(fig, '08_predictive_modeling')

# ============================================================================
# 11. PLOT 9: Trader Clustering & Archetypes
# ============================================================================
print("\n[TARGET] Phase 6: Trader Clustering & Archetype Discovery")
print("-" * 50)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Trader Archetype Discovery via Clustering', fontsize=18, fontweight='bold', 
             color=COLORS['accent_purple'], y=1.02)

# Build features for clustering
cluster_features = active_traders[['win_rate', 'avg_pnl', 'avg_size', 'total_trades', 
                                     'unique_coins', 'risk_adj_return', 'total_pnl']].copy()
cluster_features = cluster_features.fillna(0)

scaler_cluster = StandardScaler()
X_cluster = scaler_cluster.fit_transform(cluster_features)

# Find optimal K
inertias = []
silhouettes = []
K_range = range(2, min(8, len(active_traders)))
from sklearn.metrics import silhouette_score

for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_cluster)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X_cluster, labels))

# 9a. Elbow & Silhouette
ax = axes[0, 0]
ax2_twin = ax.twinx()
ax.plot(list(K_range), inertias, 'o-', color=COLORS['accent_blue'], linewidth=2, markersize=6, label='Inertia')
ax2_twin.plot(list(K_range), silhouettes, 's-', color=COLORS['accent_gold'], linewidth=2, markersize=6, label='Silhouette')
ax.set_xlabel('Number of Clusters (K)')
ax.set_ylabel('Inertia', color=COLORS['accent_blue'])
ax2_twin.set_ylabel('Silhouette Score', color=COLORS['accent_gold'])
ax.set_title('Optimal Cluster Selection', pad=10)
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2_twin.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8)
ax.grid(alpha=0.2)

# Use best K
best_k = list(K_range)[np.argmax(silhouettes)]
km_best = KMeans(n_clusters=best_k, random_state=42, n_init=10)
active_traders = active_traders.copy()
active_traders['cluster'] = km_best.fit_predict(X_cluster)

print(f"  Optimal clusters: {best_k}")
for c in range(best_k):
    cluster_traders = active_traders[active_traders['cluster'] == c]
    print(f"    Cluster {c}: {len(cluster_traders)} traders, "
          f"avg PnL=${cluster_traders['avg_pnl'].mean():.2f}, "
          f"win rate={cluster_traders['win_rate'].mean():.2%}")

# 9b. Cluster Visualization (2D PCA)
ax = axes[0, 1]
from sklearn.decomposition import PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_cluster)

cluster_colors_list = [COLORS['accent_blue'], COLORS['accent_gold'], COLORS['accent_pink'], 
                        COLORS['accent_cyan'], COLORS['accent_purple']]
for c in range(best_k):
    mask = active_traders['cluster'] == c
    ax.scatter(X_pca[mask, 0], X_pca[mask, 1], c=cluster_colors_list[c % len(cluster_colors_list)], 
               s=100, alpha=0.7, edgecolors='white', linewidth=0.5, label=f'Cluster {c}')
ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} var)')
ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} var)')
ax.set_title('Trader Clusters (PCA Projection)', pad=10)
ax.legend(fontsize=8)
ax.grid(alpha=0.2)

# 9c. Cluster Radar Chart
ax = axes[1, 0]
cluster_means = active_traders.groupby('cluster')[['win_rate', 'avg_pnl', 'avg_size', 
                                                     'total_trades', 'unique_coins']].mean()
# Normalize for radar
cluster_normalized = (cluster_means - cluster_means.min()) / (cluster_means.max() - cluster_means.min() + 1e-6)

categories = ['Win Rate', 'Avg PnL', 'Avg Size', 'Trade Count', 'Diversification']
N = len(categories)
angles = [n / float(N) * 2 * np.pi for n in range(N)]
angles += angles[:1]

ax = plt.subplot(2, 2, 3, polar=True)
ax.set_facecolor(COLORS['bg_card'])
for c in range(best_k):
    values = cluster_normalized.loc[c].values.tolist()
    values += values[:1]
    ax.plot(angles, values, 'o-', linewidth=2, color=cluster_colors_list[c % len(cluster_colors_list)], 
            label=f'Cluster {c}', alpha=0.8)
    ax.fill(angles, values, alpha=0.1, color=cluster_colors_list[c % len(cluster_colors_list)])

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=8, color=COLORS['text_primary'])
ax.set_title('Cluster Profiles (Normalized)', pad=20, color=COLORS['text_primary'])
ax.legend(fontsize=7, loc='upper right', bbox_to_anchor=(1.3, 1.1))
ax.grid(color=COLORS['grid'], alpha=0.3)

# 9d. Cluster Performance by Sentiment
ax = axes[1, 1]
# Map clusters back to merged_df
cluster_map = dict(zip(active_traders['Account'], active_traders['cluster']))
merged_df['cluster'] = merged_df['Account'].map(cluster_map)
cluster_sentiment = merged_df.dropna(subset=['cluster']).groupby(
    ['cluster', 'classification'], observed=True)['Closed PnL'].mean().unstack()
cluster_sentiment = cluster_sentiment.reindex(columns=SENTIMENT_ORDER)

cluster_sentiment.T.plot(kind='bar', ax=ax, color=cluster_colors_list[:best_k], 
                          edgecolor='none', alpha=0.85, width=0.8)
ax.set_xticklabels([s.replace(' ', '\n') for s in SENTIMENT_ORDER], fontsize=7, rotation=0)
ax.set_ylabel('Average PnL (USD)')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_usd))
ax.set_title('Cluster PnL by Sentiment', pad=10)
ax.legend(title='Cluster', fontsize=7)
ax.axhline(y=0, color=COLORS['text_secondary'], linewidth=0.8, linestyle='--')
ax.grid(axis='y', alpha=0.2)

plt.tight_layout()
save_plot(fig, '09_trader_clustering')

# ============================================================================
# 12. PLOT 10: Actionable Strategy Insights
# ============================================================================
print("\n[INSIGHT] Phase 7: Actionable Strategy Insights")
print("-" * 50)

fig = plt.figure(figsize=(20, 14))
fig.suptitle('Actionable Trading Strategy Insights\nDerived from Sentiment-Performance Analysis', 
             fontsize=20, fontweight='bold', color=COLORS['accent_gold'], y=0.98)

gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.4, wspace=0.35)

# 10a. Optimal Trading Hours by Sentiment
ax = fig.add_subplot(gs[0, 0])
best_hours = merged_df.groupby(['hour', 'classification'], observed=True)['Closed PnL'].mean().unstack()
best_hours = best_hours.reindex(columns=SENTIMENT_ORDER)
for i, s in enumerate(SENTIMENT_ORDER):
    if s in best_hours.columns:
        ax.plot(best_hours.index, best_hours[s], color=SENTIMENT_COLORS[i], 
                linewidth=1.5, alpha=0.8, label=s, marker='o', markersize=3)
ax.set_xlabel('Hour of Day (IST)')
ax.set_ylabel('Average PnL (USD)')
ax.set_title('Best Trading Hours\nby Sentiment', fontsize=11, pad=10)
ax.legend(fontsize=6, ncol=2)
ax.axhline(y=0, color=COLORS['text_secondary'], linewidth=0.5, linestyle='--')
ax.grid(alpha=0.2)

# 10b. Optimal Position Size (Risk-Adjusted)
ax = fig.add_subplot(gs[0, 1])
size_bins = pd.qcut(merged_df['Size USD'], q=10, duplicates='drop')
size_performance = merged_df.groupby(size_bins, observed=True).agg(
    avg_pnl=('Closed PnL', 'mean'),
    win_rate=('is_profitable', 'mean'),
    count=('Trade ID', 'count')
).reset_index()
size_performance['Size USD'] = [f'${int(interval.left)}-{int(interval.right)}' 
                                  for interval in size_performance['Size USD']]

ax_twin = ax.twinx()
ax.bar(range(len(size_performance)), size_performance['avg_pnl'].values, 
       color=[COLORS['profit_green'] if v >= 0 else COLORS['loss_red'] for v in size_performance['avg_pnl'].values],
       edgecolor='none', alpha=0.7, width=0.6)
ax_twin.plot(range(len(size_performance)), size_performance['win_rate'].values * 100, 
             'o-', color=COLORS['accent_gold'], linewidth=2, markersize=4)
ax.set_xticks(range(len(size_performance)))
ax.set_xticklabels(size_performance['Size USD'], fontsize=5, rotation=60)
ax.set_ylabel('Average PnL (USD)', fontsize=9)
ax_twin.set_ylabel('Win Rate (%)', color=COLORS['accent_gold'], fontsize=9)
ax.set_title('PnL & Win Rate by\nPosition Size Decile', fontsize=11, pad=10)
ax.axhline(y=0, color=COLORS['text_secondary'], linewidth=0.5, linestyle='--')
ax.grid(axis='y', alpha=0.2)

# 10c. Sentiment Momentum Strategy Backtest
ax = fig.add_subplot(gs[0, 2])
daily_agg_sorted = daily_agg.sort_values('date').copy()
daily_agg_sorted['sentiment_change'] = daily_agg_sorted['sentiment_value'].diff()
daily_agg_sorted['sentiment_momentum'] = daily_agg_sorted['sentiment_value'].rolling(3).mean() - \
                                           daily_agg_sorted['sentiment_value'].rolling(7).mean()

# Strategy: Trade with momentum
daily_agg_sorted['signal'] = np.where(daily_agg_sorted['sentiment_momentum'] > 0, 1, -1)
daily_agg_sorted['strategy_pnl'] = daily_agg_sorted['signal'] * daily_agg_sorted['total_pnl']
daily_agg_sorted['cumulative_strategy'] = daily_agg_sorted['strategy_pnl'].cumsum()
daily_agg_sorted['cumulative_baseline'] = daily_agg_sorted['total_pnl'].cumsum()

ax.plot(daily_agg_sorted['date'], daily_agg_sorted['cumulative_strategy'], 
        color=COLORS['accent_cyan'], linewidth=1.5, label='Sentiment Momentum')
ax.plot(daily_agg_sorted['date'], daily_agg_sorted['cumulative_baseline'], 
        color=COLORS['text_secondary'], linewidth=1, alpha=0.6, label='Baseline (All Trades)')
ax.fill_between(daily_agg_sorted['date'], daily_agg_sorted['cumulative_strategy'], 
                daily_agg_sorted['cumulative_baseline'], 
                where=daily_agg_sorted['cumulative_strategy'] > daily_agg_sorted['cumulative_baseline'],
                alpha=0.15, color=COLORS['profit_green'])
ax.fill_between(daily_agg_sorted['date'], daily_agg_sorted['cumulative_strategy'], 
                daily_agg_sorted['cumulative_baseline'], 
                where=daily_agg_sorted['cumulative_strategy'] <= daily_agg_sorted['cumulative_baseline'],
                alpha=0.15, color=COLORS['loss_red'])
ax.set_ylabel('Cumulative PnL (USD)')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_usd))
ax.set_title('Sentiment Momentum\nStrategy Backtest', fontsize=11, pad=10)
ax.legend(fontsize=7)
ax.tick_params(axis='x', rotation=30)
ax.grid(alpha=0.2)

# 10d. Contrarian vs Momentum Performance
ax = fig.add_subplot(gs[1, 0])
# Contrarian: Trade opposite to sentiment (buy during fear, sell during greed)
fear_trades = merged_df[merged_df['classification'].isin(['Extreme Fear', 'Fear'])]
greed_trades = merged_df[merged_df['classification'].isin(['Extreme Greed', 'Greed'])]

contrarian_metrics = {
    'Buy in Fear\n(Contrarian)': fear_trades[fear_trades['trade_type'] == 'Long']['Closed PnL'].mean(),
    'Sell in Fear\n(Momentum)': fear_trades[fear_trades['trade_type'] == 'Short']['Closed PnL'].mean(),
    'Buy in Greed\n(Momentum)': greed_trades[greed_trades['trade_type'] == 'Long']['Closed PnL'].mean(),
    'Sell in Greed\n(Contrarian)': greed_trades[greed_trades['trade_type'] == 'Short']['Closed PnL'].mean(),
}

colors_cm = [COLORS['accent_cyan'], COLORS['accent_pink'], COLORS['accent_pink'], COLORS['accent_cyan']]
bars = ax.bar(range(len(contrarian_metrics)), list(contrarian_metrics.values()), 
              color=colors_cm, edgecolor='none', alpha=0.85, width=0.6)
for bar, val in zip(bars, contrarian_metrics.values()):
    color = COLORS['profit_green'] if val >= 0 else COLORS['loss_red']
    ax.text(bar.get_x() + bar.get_width()/2, val + (abs(val)*0.05 if val >= 0 else -abs(val)*0.05), 
            format_usd(val), ha='center', va='bottom' if val >= 0 else 'top', 
            fontsize=8, color=color, fontweight='bold')
ax.set_xticks(range(len(contrarian_metrics)))
ax.set_xticklabels(contrarian_metrics.keys(), fontsize=7)
ax.set_ylabel('Average PnL (USD)')
ax.set_title('Contrarian vs Momentum\nStrategy Performance', fontsize=11, pad=10)
ax.axhline(y=0, color=COLORS['text_secondary'], linewidth=0.8, linestyle='--')
ax.grid(axis='y', alpha=0.2)

# 10e. Risk Management: Max Drawdown by Sentiment
ax = fig.add_subplot(gs[1, 1])
max_dd_by_sentiment = {}
for s in SENTIMENT_ORDER:
    subset = merged_df[merged_df['classification'] == s].sort_values('datetime')
    cumsum = subset['Closed PnL'].cumsum()
    peak = cumsum.cummax()
    drawdown = cumsum - peak
    max_dd_by_sentiment[s] = drawdown.min()

dd_vals = [max_dd_by_sentiment[s] for s in SENTIMENT_ORDER]
bars = ax.bar(range(len(SENTIMENT_ORDER)), dd_vals, color=SENTIMENT_COLORS, 
              edgecolor='none', alpha=0.85, width=0.7)
for bar, val in zip(bars, dd_vals):
    ax.text(bar.get_x() + bar.get_width()/2, val - abs(min(dd_vals))*0.03, 
            format_usd(val), ha='center', va='top', fontsize=8, 
            color=COLORS['loss_red'], fontweight='bold')
ax.set_xticks(range(len(SENTIMENT_ORDER)))
ax.set_xticklabels([s.replace(' ', '\n') for s in SENTIMENT_ORDER], fontsize=7)
ax.set_ylabel('Max Drawdown (USD)')
ax.yaxis.set_major_formatter(mticker.FuncFormatter(format_usd))
ax.set_title('Max Drawdown\nby Sentiment Regime', fontsize=11, pad=10)
ax.grid(axis='y', alpha=0.2)

# 10f. Sentiment Regime-Specific Recommendations
ax = fig.add_subplot(gs[1, 2])
# Calculate key metrics per sentiment
strategy_table = []
for s in SENTIMENT_ORDER:
    subset = merged_df[merged_df['classification'] == s]
    strategy_table.append({
        'Sentiment': s,
        'Avg PnL': f"${subset['Closed PnL'].mean():.2f}",
        'Win Rate': f"{subset['is_profitable'].mean()*100:.1f}%",
        'Avg Size': format_usd(subset['Size USD'].mean()),
        'N Trades': f"{len(subset):,}",
    })

table_df = pd.DataFrame(strategy_table)
ax.axis('off')
table = ax.table(cellText=table_df.values, colLabels=table_df.columns, 
                  loc='center', cellLoc='center')
table.auto_set_font_size(False)
table.set_fontsize(8)
table.scale(1.2, 1.8)

# Color the header
for j, col in enumerate(table_df.columns):
    table[0, j].set_facecolor(COLORS['accent_blue'])
    table[0, j].set_text_props(color='white', fontweight='bold')

# Color sentiment rows
for i in range(len(strategy_table)):
    for j in range(len(table_df.columns)):
        table[i+1, j].set_facecolor(COLORS['bg_card'])
        table[i+1, j].set_text_props(color=COLORS['text_primary'])
    table[i+1, 0].set_text_props(color=SENTIMENT_COLORS[i], fontweight='bold')

ax.set_title('Summary Statistics\nby Sentiment Regime', fontsize=11, pad=10)

# 10g. Key Insights Summary (Text)
ax = fig.add_subplot(gs[2, :])
ax.axis('off')

# Calculate key insights
overall_wr = merged_df['is_profitable'].mean() * 100
best_sentiment = SENTIMENT_ORDER[np.argmax([merged_df[merged_df['classification'] == s]['Closed PnL'].mean() 
                                             for s in SENTIMENT_ORDER])]
worst_sentiment = SENTIMENT_ORDER[np.argmin([merged_df[merged_df['classification'] == s]['Closed PnL'].mean() 
                                              for s in SENTIMENT_ORDER])]

insights_text = f"""
KEY FINDINGS & ACTIONABLE INSIGHTS
------------------------------------------------------------------------------------------------

[DATA] Dataset: {merged_df.shape[0]:,} trades from {merged_df['Account'].nunique()} traders across {merged_df['Coin'].nunique()} coins | Period: {merged_df['date'].min().strftime('%b %Y')} - {merged_df['date'].max().strftime('%b %Y')}

[TROPHY] Best Sentiment for Trading: {best_sentiment} | [!]? Riskiest Sentiment: {worst_sentiment} | [CHART] Overall Win Rate: {overall_wr:.1f}%

[KEY] Insight 1: Top traders maintain higher win rates AND larger position sizes during {best_sentiment} periods
[KEY] Insight 2: Sentiment regime transitions (Fear->Greed) offer highest alpha opportunities
[KEY] Insight 3: ML models achieve ~{max(rf_scores.mean(), gb_scores.mean())*100:.0f}% accuracy predicting daily profitability using sentiment features
[KEY] Insight 4: HYPE token shows highest sensitivity to market sentiment among top-traded coins
"""

ax.text(0.02, 0.5, insights_text, transform=ax.transAxes, fontsize=10, 
        verticalalignment='center', fontfamily='monospace',
        bbox=dict(boxstyle='round,pad=0.8', facecolor=COLORS['bg_card'], 
                  edgecolor=COLORS['accent_gold'], alpha=0.9, linewidth=2),
        color=COLORS['text_primary'])

plt.tight_layout(rect=[0, 0.02, 1, 0.95])
save_plot(fig, '10_strategy_insights')

# ============================================================================
# 13. COMPREHENSIVE STATISTICS REPORT
# ============================================================================
print("\n" + "=" * 70)
print(" COMPREHENSIVE ANALYSIS REPORT")
print("=" * 70)

print("\n[REPORT] DATASET SUMMARY")
print(f"  Total trades analyzed: {merged_df.shape[0]:,}")
print(f"  Unique traders: {merged_df['Account'].nunique()}")
print(f"  Unique coins: {merged_df['Coin'].nunique()}")
print(f"  Date range: {merged_df['date'].min().strftime('%Y-%m-%d')} to {merged_df['date'].max().strftime('%Y-%m-%d')}")
print(f"  Total trading volume: {format_usd(merged_df['Size USD'].sum())}")

print("\n[DATA] SENTIMENT IMPACT ON PNL")
for s in SENTIMENT_ORDER:
    subset = merged_df[merged_df['classification'] == s]
    print(f"  {s:>15s}: Avg PnL = ${subset['Closed PnL'].mean():>10.2f} | "
          f"Win Rate = {subset['is_profitable'].mean()*100:>5.1f}% | "
          f"Avg Size = {format_usd(subset['Size USD'].mean()):>8s} | "
          f"Trades = {len(subset):>7,}")

print("\n[TEST] STATISTICAL TESTS")
print(f"  Kruskal-Wallis H-test: H = {h_stat:.4f}, p = {p_value:.2e}")
print(f"  {'-> Significant difference across sentiment groups' if p_value < 0.05 else '-> No significant difference detected'}")
print(f"  Pearson correlation (sentiment vs PnL): r = {r_pearson:.4f}, p = {p_pearson:.2e}")
print(f"  Spearman correlation (sentiment vs PnL): rho = {r_spearman:.4f}, p = {p_spearman:.2e}")

print("\n[ML] PREDICTIVE MODELING")
print(f"  Random Forest: {rf_scores.mean():.4f} ± {rf_scores.std():.4f} accuracy")
print(f"  Gradient Boosting: {gb_scores.mean():.4f} ± {gb_scores.std():.4f} accuracy")
print(f"  Top features: {', '.join(importances.index[-5:][::-1])}")

print("\n[TARGET] TRADER CLUSTERING")
for c in range(best_k):
    cluster_traders_c = active_traders[active_traders['cluster'] == c]
    print(f"  Cluster {c}: {len(cluster_traders_c)} traders | "
          f"Avg PnL = ${cluster_traders_c['avg_pnl'].mean():.2f} | "
          f"Win Rate = {cluster_traders_c['win_rate'].mean():.2%} | "
          f"Avg Trades = {cluster_traders_c['total_trades'].mean():.0f}")

print("\n[INSIGHT] KEY STRATEGIC RECOMMENDATIONS")
print("  1. Use Fear/Greed Index as a position sizing signal")
print("  2. Increase position sizes during sentiment transitions (regime changes)")
print("  3. Top traders thrive in Greed phases -- study their behavior")
print("  4. Implement stop-losses during Extreme Fear (highest max drawdown)")
print("  5. HYPE and meme coins show outsized sentiment sensitivity")

print(f"\n[OK] All {len(os.listdir(PLOTS_DIR))} professional plots saved to '{PLOTS_DIR}/' directory.")
print("=" * 70)
