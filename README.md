# Primetrade.ai - Bitcoin Market Sentiment and Trader Performance Analysis

**Assignment Submission**
**Topic:** Exploring the relationship between Bitcoin Market Sentiment (Fear and Greed Index) and Hyperliquid trader performance to uncover hidden patterns and deliver actionable trading insights.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Datasets Used](#datasets-used)
3. [Project Structure](#project-structure)
4. [Requirements and Installation](#requirements-and-installation)
5. [How to Run](#how-to-run)
6. [Analysis Breakdown](#analysis-breakdown)
7. [Key Findings](#key-findings)
8. [Outputs](#outputs)
9. [Limitations](#limitations)
10. [References](#references)

---

## Project Overview

This project is part of the Primetrade.ai data analyst assignment. The main goal is to understand whether market sentiment, specifically the Bitcoin Fear and Greed Index, has any measurable impact on how traders perform on the Hyperliquid decentralized exchange.

The analysis goes beyond just looking at surface-level correlations. It tries to identify hidden patterns in trader behavior across different sentiment regimes, segments traders into distinct archetypes using machine learning, and builds an interactive dashboard to visualize everything in one place.

The hypothesis going into this was fairly straightforward: traders should perform better when the market is in a greed phase because momentum is on their side, and they should struggle during fear periods because of high volatility and uncertainty. As the results show, the actual picture is more nuanced than that.

---

## Datasets Used

### 1. historical_data.csv

This file contains trade-level data sourced from the Hyperliquid DEX. Each row represents a single trade executed by a trader.

Key columns:
- `Account` - wallet address of the trader
- `Coin` - the asset being traded (BTC, ETH, SOL, etc.)
- `Side` - whether the trade was a BUY or SELL
- `Execution Price` - the price at which the trade was filled
- `Size Tokens` - trade size in tokens
- `Size USD` - trade size in US dollars
- `Closed PnL` - profit or loss realized from the trade
- `Fee` - trading fee paid
- `Timestamp IST` - trade timestamp in Indian Standard Time

Total file size is approximately 45 MB, which means it has a reasonably large number of individual trades to work with.

### 2. fear_greed_index.csv

This file contains daily Bitcoin sentiment data from 2018 to 2025. The Fear and Greed Index is a composite score ranging from 0 (Extreme Fear) to 100 (Extreme Greed), published by Alternative.me.

Key columns:
- `date` - the date of the reading
- `value` - numerical score from 0 to 100
- `classification` - text label (Extreme Fear, Fear, Neutral, Greed, Extreme Greed)

---

## Project Structure

```
Primetrade.ai/
|
|-- primetrade_analysis.ipynb     # Main Jupyter notebook with all analysis
|-- analysis.py                   # Standalone Python script version
|-- historical_data.csv           # Hyperliquid trade data (input)
|-- fear_greed_index.csv          # Fear and Greed Index data (input)
|-- README.md                     # This file
|
|-- outputs/
    |-- 01_fg_eda.png                  # Fear and Greed timeline and distribution
    |-- 02_trader_eda.png              # General trader EDA plots
    |-- 03_sentiment_performance.png   # PnL and win rate by sentiment zone
    |-- 04_buysell_sentiment.png       # Buy vs Sell breakdown by sentiment
    |-- 05_elbow.png                   # K-Means elbow curve for choosing k
    |-- 06_clusters.png                # Trader cluster PCA plot and feature heatmap
    |-- 07_hourly.png                  # Hourly trading patterns (IST)
    |-- 08_asset_sentiment.png         # Asset x Sentiment mean PnL heatmap
    |-- 09_rolling_metrics.png         # Rolling 7-day FG, Win Rate, Volume
    |-- 10_dow_analysis.png            # Day-of-week patterns
    |-- 11_transitions.png             # Win rate by sentiment transition
    |-- 12_top_trader_sentiment.png    # Top-10 traders performance across zones
    |-- 13_strategy.png                # Best and worst sentiment zones per asset
    |-- dashboard.html                 # Interactive Plotly dashboard (5 MB)
    |-- pnl_by_sentiment.csv           # Mean/median PnL aggregated by sentiment
    |-- winrate_by_sentiment.csv       # Win rate grouped by sentiment
    |-- volume_by_sentiment.csv        # Trading volume by sentiment zone
    |-- trader_profiles.csv            # Per-account aggregate statistics
    |-- cluster_profiles.csv           # K-Means cluster feature averages
    |-- asset_sentiment_pnl.csv        # Mean PnL per asset per sentiment
    |-- daily_fg_pnl.csv               # Daily FG index vs total PnL
```

---

## Requirements and Installation

The project uses Python 3.11. All dependencies are standard data science libraries.

### Required Packages

```
pandas==2.1.4
numpy==1.26.4
matplotlib==3.7.2
seaborn==0.13.2
scipy==1.15.2
scikit-learn==1.6.1
plotly==6.8.0
ipykernel==6.30.1
nbconvert==7.17.1
```

### Installation

If you are setting this up fresh, install all dependencies with:

```bash
pip install pandas numpy matplotlib seaborn scipy scikit-learn plotly ipykernel nbconvert
```

To confirm everything is installed correctly, you can run:

```bash
pip list | grep -E "pandas|numpy|matplotlib|seaborn|scipy|scikit|plotly"
```

No additional configuration is needed. The notebook reads the CSV files from the same directory it is placed in, so make sure `historical_data.csv` and `fear_greed_index.csv` are in the same folder as the notebook before running.

---

## How to Run

### Option 1: Open in Jupyter Notebook (Recommended)

```bash
cd path/to/Primetrade.ai
jupyter notebook primetrade_analysis.ipynb
```

Once the notebook opens, go to **Kernel > Restart and Run All** to execute all cells from top to bottom.

### Option 2: Run via Command Line (nbconvert)

This will execute the notebook non-interactively and save all outputs back into the `.ipynb` file:

```bash
python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 primetrade_analysis.ipynb
```

### Option 3: Run the Python Script

If you do not want to use Jupyter at all, the standalone script version can be run directly:

```bash
python analysis.py
```

This will produce the same charts and CSV outputs in the `outputs/` folder.

### Viewing the Dashboard

After running the notebook, open the interactive dashboard in any browser:

```
outputs/dashboard.html
```

No internet connection is required to view it because all Plotly assets are embedded inline.

---

## Analysis Breakdown

The notebook is organized into 9 sections. Here is a walkthrough of what each section does and why.

### Section 0: Imports and Configuration

Loads all required libraries, sets pandas display options, and applies a dark grid theme to all matplotlib charts. Nothing unusual here.

### Section 1: Data Loading and Cleaning

Both datasets are loaded and inspected. The main cleaning steps for the trades data are:

- Column names are normalized to lowercase with underscores
- The `Timestamp IST` column is parsed as a proper datetime object
- Numeric columns (`execution_price`, `size_usd`, `closed_pnl`, `fee`, etc.) are converted with `pd.to_numeric` using `errors='coerce'` so bad values become NaN instead of crashing
- Rows with no valid timestamp are dropped
- The `side` column is uppercased and stripped of whitespace

For the Fear and Greed data:
- `date` is parsed as datetime
- `classification` is converted to an ordered categorical variable (Extreme Fear < Fear < Neutral < Greed < Extreme Greed) so it sorts correctly in charts and groupby operations

The two datasets are merged on date (as a string key) using a left join so that all trades are retained even if a sentiment reading is missing for that day.

### Section 2: Exploratory Data Analysis

This section has two parts.

**2.1 Fear and Greed Overview:** Plots the daily FG Index from 2018 to 2025, shows the sentiment distribution across all years, computes yearly averages, and plots a histogram. The market has spent more days in Fear than Greed historically, which is worth keeping in mind when interpreting performance results.

**2.2 Trader Data Overview:** Shows the top traded assets (BTC dominates), the BUY vs SELL split (roughly 50/50), the PnL distribution (clipped to plus or minus 800 USD for visibility), daily trading volume over time, top 10 traders by total PnL, and the trade count by day of week.

### Section 3: Sentiment vs. Trader Performance Correlation

This is the core analytical section.

First, the dataset is filtered to only closed trades (where PnL is non-zero) that also have a sentiment reading. A binary `win` column is created (1 if PnL > 0, else 0).

**Mean and Median PnL by Sentiment:** Aggregated using groupby on the ordered sentiment categorical column. Both mean and sum are computed because mean can be skewed by a few large trades.

**Win Rate by Sentiment:** Simply the proportion of winning trades in each sentiment zone.

**Kruskal-Wallis Test:** A non-parametric statistical test is used instead of ANOVA because the PnL distribution is far from normal (it has heavy tails and outliers). The test checks whether the PnL distributions across the five sentiment groups are statistically the same or different.

**Pearson Correlation:** Computes the linear correlation between the daily FG index value and the total PnL summed across all traders that day. This gives a daily-level view rather than a trade-level view.

Several charts are produced: a bar chart of mean PnL per sentiment, a win rate bar chart, a scatter plot of FG vs daily PnL with a regression line, and boxplots of PnL by sentiment (clipped to plus or minus 500 USD so the boxes are visible).

### Section 4: Trader Profiling and Segmentation

A per-account profile is built with these features: total PnL, mean PnL per trade, total trades, win count, total volume, average trade size, total fees paid, number of unique coins traded, and number of active days.

Three derived metrics are also calculated: win rate, ROI (total PnL divided by total volume), and fee ratio (total fees divided by total volume).

K-Means clustering is then applied with k=4 after standardizing features using StandardScaler. The optimal k was chosen using the elbow method on inertia values from k=2 to k=8.

PCA reduces the five clustering features to two dimensions for visualization.

Clusters are assigned human-readable labels based on which cluster has the highest value for total PnL (Profit Whale), most trades (High-Freq Trader), and highest win rate (Consistent Winner). The fourth cluster defaults to Average Trader.

### Section 5: Hidden Pattern Mining

**5.1 Hour-of-Day Alpha (IST):** Aggregates closed trades by hour of day to find which hours produce the best mean PnL. This can reveal whether certain market sessions (e.g., US open, Asian session) are systematically more profitable.

**5.2 Asset x Sentiment Heatmap:** Computes mean PnL for each asset under each sentiment regime. The top 12 assets by absolute total PnL are shown. This is useful for identifying which coins perform well in which market conditions.

**5.3 Rolling 7-Day Metrics:** Three time series are plotted together: the rolling 7-day average FG index, the rolling 7-day win rate, and the rolling 7-day trading volume. This gives a visual sense of how these metrics co-move over time.

**5.4 Day-of-Week Analysis:** Mean PnL and trade count broken down by day of the week. Crypto markets run 24/7, but there are still patterns in trader activity across the week.

**5.5 Sentiment Transition Win Rate:** Looks at how win rates change when the market transitions from one sentiment zone to another (e.g., from Extreme Fear to Fear). The previous sentiment is captured by shifting the sentiment column within each trader's trade history. The top 8 most common transitions are plotted.

**5.6 Top-10 Trader Performance Across Sentiment Zones:** A heatmap showing the total PnL of the top 10 traders (by overall PnL) broken down by sentiment zone. This reveals whether top traders are consistently good or if they depend heavily on specific market conditions.

### Section 6: Strategy Recommendations

Identifies regime-agnostic assets: coins that produced positive mean PnL in every sentiment zone. Also finds the best and worst sentiment zone for each of the top assets.

### Section 7: Interactive Dashboard

Builds a fully interactive Plotly dashboard with 8 subplots covering the key findings. The dashboard is dark-themed and saved as a standalone HTML file.

### Section 8: Export Summary Tables

Exports 7 CSV files to the `outputs/` folder covering PnL by sentiment, win rate by sentiment, volume by sentiment, trader profiles, cluster profiles, asset-sentiment PnL, and daily FG vs PnL.

### Section 9: Key Findings and Conclusions

Markdown summary of the statistical results, mean PnL by sentiment, trader archetypes, and strategic recommendations.

---

## Key Findings

### Statistical Tests

**Kruskal-Wallis Test (PnL across sentiment groups):**
The test returned a highly significant result (p < 0.0001), meaning the PnL distributions are statistically different across sentiment zones. This confirms that sentiment does matter, not just as a background variable but as something that meaningfully shifts the distribution of outcomes.

**Pearson Correlation (Daily FG vs. Total Daily PnL):**
The correlation was weak (r = -0.083, p = 0.07), which means the raw FG index number on a given day does not linearly predict how much total PnL is generated that day. This suggests the relationship is non-linear or that the effect only shows up at the individual trade level rather than in aggregate daily PnL.

### Sentiment and Performance

Contrary to the initial hypothesis, Extreme Greed produced the highest mean PnL per trade, but Fear also produced surprisingly high mean returns. Neutral sentiment had the lowest mean PnL, which makes sense because choppy, directionless markets are hard to trade profitably.

| Sentiment | Mean PnL per Trade | Interpretation |
|---|---|---|
| Extreme Greed | $130 | Highest. Momentum and FOMO benefit skilled traders. |
| Fear | $112 | Counter-intuitively high. Experienced traders buy dips effectively. |
| Greed | $85 | Positive but moderate. |
| Neutral | $71 | Lowest. Choppy markets reduce edge. |
| Extreme Fear | $71 | Low but still positive. Contrarian plays show up here. |

### Trader Archetypes (K-Means, k=4)

Four distinct trader types emerged from the clustering:

| Cluster | Label | Key Trait |
|---|---|---|
| C0 | Average Trader | Moderate frequency and moderate returns across the board. |
| C1 | Consistent Winner | Highest win rate. Trades frequently but with above-average precision. |
| C2 | High-Freq Trader | Most number of trades. Individual trade PnL is modest. |
| C3 | Profit Whale | Extremely large total PnL driven by very large position sizes. |

### Time-Based Patterns

There are noticeable differences in mean PnL by hour of day (IST), suggesting certain market sessions are systematically more productive. Mid-week days also tend to see higher trade counts than weekends, though the PnL difference is not as pronounced.

### Regime-Agnostic Assets

A subset of assets produced positive mean PnL across all five sentiment zones. These tend to be the more liquid, well-established coins with tighter spreads and more predictable price action.

---

## Outputs

All output files are saved to the `outputs/` subdirectory after running the notebook.

| File | Type | Description |
|---|---|---|
| dashboard.html | HTML | Full interactive Plotly dashboard (8 subplots) |
| pnl_by_sentiment.csv | CSV | Mean, median, sum, count of PnL per sentiment zone |
| winrate_by_sentiment.csv | CSV | Win rate percentage per sentiment zone |
| volume_by_sentiment.csv | CSV | Trade count and volume by sentiment zone |
| trader_profiles.csv | CSV | Per-account aggregated statistics and cluster labels |
| cluster_profiles.csv | CSV | Mean feature values per cluster |
| asset_sentiment_pnl.csv | CSV | Mean PnL for each coin under each sentiment |
| daily_fg_pnl.csv | CSV | Daily FG index value paired with total PnL |
| 01 to 13 .png | PNG | Individual chart exports for each analysis section |

---

## Limitations

A few things are worth being transparent about:

1. **Data scope:** The historical_data.csv only covers a specific window of Hyperliquid activity. The results may not generalize to other exchanges or time periods.

2. **Causality vs. correlation:** Even though the Kruskal-Wallis test shows that PnL distributions differ across sentiment zones, this does not prove that sentiment causes the difference. Many other factors such as market volatility, BTC price level, and macro events correlate with sentiment and could be the real drivers.

3. **Survivorship bias:** The dataset likely contains only traders who have some activity on record. Traders who lost all their capital and quit may not be represented, which could make the overall statistics look more optimistic than reality.

4. **Closed PnL limitations:** Using only closed PnL misses open positions. A trader with large unrealized losses would appear to have low or zero PnL in this analysis.

5. **K-Means assumptions:** K-Means assumes clusters are roughly spherical and equally sized, which may not perfectly match the actual distribution of trader behavior. The results should be treated as a useful approximation rather than ground truth.

6. **Timestamp timezone:** The timestamp column is labeled IST. If any trades were recorded in UTC or another timezone before being converted, the hourly analysis could be slightly off.

---

## References

- Alternative.me Fear and Greed Index: https://alternative.me/crypto/fear-and-greed-index/
- Hyperliquid DEX: https://hyperliquid.xyz
- Pandas documentation: https://pandas.pydata.org/docs/
- Scikit-learn KMeans: https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html
- Scipy Kruskal-Wallis: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.kruskal.html
- Plotly Python documentation: https://plotly.com/python/
- Seaborn documentation: https://seaborn.pydata.org/
