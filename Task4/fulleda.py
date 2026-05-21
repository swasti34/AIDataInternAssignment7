# =========================================================
# TASK 04 — FULL EDA REPORT [CAPSTONE]
# =========================================================

import requests
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# =========================================================
# STEP 1 — FETCH REAL DATA FROM API
# =========================================================

url = (
    "https://api.coingecko.com/api/v3/coins/markets"
    "?vs_currency=usd"
    "&order=market_cap_desc"
    "&per_page=50"
    "&page=1"
    "&sparkline=false"
)

response = requests.get(url)
data = response.json()

# =========================================================
# STEP 2 — CREATE DATAFRAME
# =========================================================

df = pd.DataFrame(data)

# Select important columns
df = df[[
    "name",
    "symbol",
    "current_price",
    "market_cap",
    "total_volume",
    "price_change_percentage_24h",
    "circulating_supply"
]]

print("\nDataset Preview:")
print(df.head())

# Save dataset
df.to_csv("crypto_data.csv", index=False)

# =========================================================
# STEP 3 — FULL EDA CHECKLIST
# =========================================================

print("\n================ SHAPE ================")
print(df.shape)

print("\n================ INFO ================")
print(df.info())

print("\n================ NULL VALUES ================")
print(df.isnull().sum())

print("\n================ DESCRIBE ================")
print(df.describe())

print("\n================ VALUE COUNTS ================")
print(df["symbol"].value_counts().head())

# =========================================================
# STEP 4 — DATA CLEANING
# =========================================================

# Fill missing values if any
df.fillna(0, inplace=True)

# =========================================================
# STEP 5 — HISTOGRAM
# =========================================================

plt.figure(figsize=(8,5))

sns.histplot(
    df["current_price"],
    bins=20,
    kde=True
)

plt.title("Distribution of Cryptocurrency Prices")
plt.xlabel("Price (USD)")
plt.ylabel("Frequency")

plt.savefig("histogram_price.png")
plt.show()

# =========================================================
# STEP 6 — BOXPLOT
# =========================================================

plt.figure(figsize=(8,5))

sns.boxplot(
    x=df["price_change_percentage_24h"]
)

plt.title("24H Price Change Distribution")

plt.savefig("boxplot_price_change.png")
plt.show()

# =========================================================
# STEP 7 — BAR CHART
# =========================================================

top10 = df.nlargest(10, "market_cap")

plt.figure(figsize=(12,6))

sns.barplot(
    x="name",
    y="market_cap",
    data=top10
)

plt.xticks(rotation=45)

plt.title("Top 10 Coins by Market Cap")
plt.xlabel("Coin")
plt.ylabel("Market Cap")

plt.savefig("bar_market_cap.png")
plt.show()

# =========================================================
# STEP 8 — SCATTER PLOT
# =========================================================

plt.figure(figsize=(8,6))

sns.scatterplot(
    x="market_cap",
    y="total_volume",
    data=df
)

plt.title("Market Cap vs Total Volume")
plt.xlabel("Market Cap")
plt.ylabel("Total Volume")

plt.savefig("scatter_marketcap_volume.png")
plt.show()

# =========================================================
# STEP 9 — CORRELATION HEATMAP
# =========================================================

numeric_df = df.select_dtypes(include="number")

corr = numeric_df.corr()

plt.figure(figsize=(8,6))

sns.heatmap(
    corr,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.savefig("heatmap.png")
plt.show()

# =========================================================
# STEP 10 — PAIRPLOT (BONUS)
# =========================================================

sns.pairplot(
    numeric_df
)

plt.savefig("pairplot.png")
plt.show()

# =========================================================
# STEP 11 — GROUP COMPARISON
# =========================================================

# Create price categories
df["price_category"] = pd.cut(
    df["current_price"],
    bins=[0, 1, 100, 10000, 100000],
    labels=["Low", "Medium", "High", "Very High"]
)

group_summary = df.groupby("price_category")["market_cap"].mean()

print("\n================ GROUP COMPARISON ================")
print(group_summary)

# =========================================================
# STEP 12 — WRITTEN REPORT
# =========================================================

report = """
=========================================================
FULL EDA REPORT — CRYPTOCURRENCY MARKET ANALYSIS
=========================================================

OBSERVATIONS:

1. Cryptocurrency prices are highly right-skewed.
2. A few coins dominate the market capitalization.
3. Most cryptocurrencies have relatively low prices.
4. Market cap and trading volume show strong positive correlation.
5. Several outliers exist in both price and market cap.
6. Bitcoin and Ethereum heavily influence distribution shape.
7. Daily price changes are centered around small percentages.
8. Heatmap reveals volume and market cap are strongly related.
9. Pairplot shows non-linear relationships in some variables.
10. The crypto market demonstrates extremely unequal distribution.

MOST INTERESTING RELATIONSHIP:
Market cap and total trading volume appear strongly correlated,
suggesting larger projects naturally attract more trading activity.
"""

print(report)

# Save report
with open("eda_report.txt", "w") as file:
    file.write(report)

# =========================================================
# END
# =========================================================