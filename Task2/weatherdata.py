# =========================================================
# TASK 02 — DISTRIBUTION DEEP DIVE [HARD]
# =========================================================

import requests
import pandas as pd
import sqlite3
import matplotlib.pyplot as plt
import seaborn as sns

# =========================================================
# STEP 1 — FETCH WEATHER DATA
# =========================================================

cities = {
    "Kathmandu": (27.7172, 85.3240),
    "Delhi": (28.7041, 77.1025),
    "Tokyo": (35.6762, 139.6503),
    "London": (51.5074, -0.1278),
    "New York": (40.7128, -74.0060)
}

all_data = []

for city, (lat, lon) in cities.items():

    url = (
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}"
        f"&longitude={lon}"
        f"&daily=temperature_2m_max,temperature_2m_min"
        f"&forecast_days=7"
        f"&timezone=auto"
    )

    response = requests.get(url)
    data = response.json()

    df = pd.DataFrame({
        "date": data["daily"]["time"],
        "max_temp": data["daily"]["temperature_2m_max"],
        "min_temp": data["daily"]["temperature_2m_min"]
    })

    df["city"] = city

    all_data.append(df)

# Combine all cities
weather_df = pd.concat(all_data, ignore_index=True)

print("\nCombined Dataset:")
print(weather_df.head())

# =========================================================
# STEP 2 — STORE INTO SQLITE
# =========================================================

conn = sqlite3.connect("weather.db")

weather_df.to_sql(
    "weather",
    conn,
    if_exists="replace",
    index=False
)

print("\nData stored into weather.db")

# =========================================================
# STEP 3 — FULL EDA CHECKLIST
# =========================================================

print("\n================ SHAPE ================")
print(weather_df.shape)

print("\n================ INFO ================")
print(weather_df.info())

print("\n================ NULL VALUES ================")
print(weather_df.isnull().sum())

print("\n================ DESCRIBE ================")
print(weather_df.describe())

print("\n================ VALUE COUNTS ================")
print(weather_df["city"].value_counts())

# =========================================================
# STEP 4 — HISTOGRAM OF MAX TEMPERATURES
# =========================================================

plt.figure(figsize=(8,5))

sns.histplot(
    weather_df["max_temp"],
    bins=10,
    kde=True
)

plt.title("Distribution of Max Temperatures")
plt.xlabel("Max Temperature")
plt.ylabel("Frequency")

plt.savefig("histogram_max_temp.png")
plt.show()

# =========================================================
# STEP 5 — SIDE-BY-SIDE BOXPLOTS
# =========================================================

plt.figure(figsize=(10,6))

sns.boxplot(
    x="city",
    y="max_temp",
    data=weather_df
)

plt.title("Max Temperature Comparison Across Cities")

plt.savefig("boxplot_cities.png")
plt.show()

# =========================================================
# STEP 6 — OUTLIER DETECTION USING IQR
# =========================================================

Q1 = weather_df["max_temp"].quantile(0.25)
Q3 = weather_df["max_temp"].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outliers = weather_df[
    (weather_df["max_temp"] < lower_bound) |
    (weather_df["max_temp"] > upper_bound)
]

print("\n================ OUTLIERS ================")
print(outliers)

# =========================================================
# STEP 7 — KDE PLOT FOR EACH CITY
# =========================================================

plt.figure(figsize=(10,6))

for city in weather_df["city"].unique():

    sns.kdeplot(
        data=weather_df[weather_df["city"] == city],
        x="max_temp",
        label=city,
        fill=True
    )

plt.title("KDE Plot of Max Temperatures")
plt.xlabel("Temperature")
plt.legend()

plt.savefig("kde_temperatures.png")
plt.show()

# =========================================================
# STEP 8 — GROUPED SUMMARY TABLE
# =========================================================

summary = weather_df.groupby("city")["max_temp"].agg([
    "mean",
    "median",
    "std",
    "min",
    "max"
])

print("\n================ SUMMARY TABLE ================")
print(summary)

# =========================================================
# STEP 9 — OBSERVATIONS
# =========================================================

print("\n================ OBSERVATIONS ================")

observations = [
    "1. Temperature distributions vary significantly between cities.",
    "2. Some cities show wider spread indicating unstable weather.",
    "3. KDE plots reveal warmer cities shifted toward higher temperatures.",
    "4. Boxplots help visualize median differences and outliers clearly.",
    "5. Histogram indicates temperatures are not perfectly normally distributed."
]

for obs in observations:
    print(obs)

# =========================================================
# END
# =========================================================