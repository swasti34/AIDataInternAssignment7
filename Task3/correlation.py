# =========================================================
# TASK 03 — CORRELATION ANALYSIS [HARD]
# =========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# =========================================================
# STEP 1 — CREATE SYNTHETIC DATASET
# =========================================================

np.random.seed(42)

n = 50

names = [f"Student_{i+1}" for i in range(n)]

# Study hours between 1 and 10
study_hours = np.random.uniform(1, 10, n)

# Sleep hours between 4 and 9
sleep_hours = np.random.uniform(4, 9, n)

# Attendance percentage between 50 and 100
attendance_pct = np.random.uniform(50, 100, n)

# Score depends mostly on study + attendance + some randomness
score = (
    study_hours * 7 +
    attendance_pct * 0.3 +
    sleep_hours * 2 +
    np.random.normal(0, 8, n)
)

# Keep score between 0 and 100
score = np.clip(score, 0, 100)

# Passed or failed
passed = np.where(score >= 40, "Passed", "Failed")

# Create DataFrame
df = pd.DataFrame({
    "name": names,
    "study_hours": study_hours.round(2),
    "sleep_hours": sleep_hours.round(2),
    "attendance_pct": attendance_pct.round(2),
    "score": score.round(2),
    "passed": passed
})

# Save CSV
df.to_csv("students.csv", index=False)

print("\nstudents.csv created successfully!")

# =========================================================
# STEP 2 — FULL EDA CHECKLIST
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
print(df["passed"].value_counts())

# =========================================================
# STEP 3 — CORRELATION MATRIX
# =========================================================

numeric_df = df.select_dtypes(include=np.number)

corr_matrix = numeric_df.corr()

print("\n================ CORRELATION MATRIX ================")
print(corr_matrix)

# =========================================================
# STEP 4 — HEATMAP
# =========================================================

plt.figure(figsize=(8,6))

sns.heatmap(
    corr_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.savefig("heatmap.png")
plt.show()

# =========================================================
# STEP 5 — STRONGEST & WEAKEST CORRELATIONS
# =========================================================

# Remove self-correlations
corr_pairs = corr_matrix.unstack()

corr_pairs = corr_pairs[
    corr_pairs.index.get_level_values(0) !=
    corr_pairs.index.get_level_values(1)
]

# Remove duplicates
corr_pairs = corr_pairs.drop_duplicates()

# Sort correlations
sorted_corr = corr_pairs.sort_values(key=abs, ascending=False)

print("\n================ TOP 3 STRONGEST CORRELATIONS ================")

top3 = sorted_corr.head(3)

for pair, value in top3.items():
    print(f"{pair} --> {value:.2f}")

print("\n================ TOP 3 WEAKEST CORRELATIONS ================")

weak3 = sorted_corr.tail(3)

for pair, value in weak3.items():
    print(f"{pair} --> {value:.2f}")

# =========================================================
# STEP 6 — SCATTER PLOTS WITH REGRESSION
# =========================================================

# Most correlated pairs
top_pairs = list(top3.index)

for i, pair in enumerate(top_pairs[:2]):

    x_col = pair[0]
    y_col = pair[1]

    plt.figure(figsize=(7,5))

    sns.regplot(
        data=df,
        x=x_col,
        y=y_col
    )

    plt.title(f"{x_col} vs {y_col}")

    plt.savefig(f"scatter_{i+1}.png")

    plt.show()

# =========================================================
# STEP 7 — BONUS PAIRPLOT
# =========================================================

sns.pairplot(
    df,
    hue="passed"
)

plt.savefig("pairplot.png")
plt.show()

# =========================================================
# STEP 8 — WRITTEN ANALYSIS
# =========================================================

print("\n================ ANALYSIS ================")

analysis = [
    "1. Study hours show strong positive correlation with score.",
    "2. Attendance percentage also positively affects score.",
    "3. Sleep has a weaker relationship with performance.",
    "4. Students who study more generally score higher, but noise prevents perfect correlation.",
    "5. Pairplots show that passed students cluster around higher scores and attendance."
]

for line in analysis:
    print(line)

# =========================================================
# END
# =========================================================