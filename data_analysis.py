"""
data_analysis.py
================
Exploratory Data Analysis (EDA) for the Bank Customer Churn dataset.

What this file does:
  1. Shows the shape, column types and first rows of the data
  2. Checks missing values and duplicate rows
  3. Studies the distribution of the Target (Exited)
  4. Studies the relationship between every feature and the Target
  5. Draws the charts and saves them in the figures/ folder

Run:
    python data_analysis.py
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_FILE = "Churn_Modelling.csv"
FIG_DIR = "figures"
TARGET = "Exited"

# Two colors: stayed / exited
STAY_COLOR = "#257de0"   # blue
EXIT_COLOR = "#f47230"   # orange
PALETTE = {0: STAY_COLOR, 1: EXIT_COLOR}

sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 110
os.makedirs(FIG_DIR, exist_ok=True)


def save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path}")


# --------------------------------------------------------------------------
# 1) Understanding the data
# --------------------------------------------------------------------------
df = pd.read_csv(DATA_FILE)

print("=" * 60)
print("1) BASIC INFORMATION")
print("=" * 60)
print(f"Rows: {df.shape[0]}   Columns: {df.shape[1]}\n")
print(df.head(), "\n")
print(df.dtypes, "\n")
print(df.describe().T.round(2), "\n")

COLUMN_INFO = {
    "RowNumber": "Row number in the file (not useful for prediction)",
    "CustomerId": "Unique customer ID (not useful for prediction)",
    "Surname": "Customer's family name (not useful for prediction)",
    "CreditScore": "Credit score (350 - 850)",
    "Geography": "Country: France, Germany or Spain",
    "Gender": "Male / Female",
    "Age": "Customer age in years",
    "Tenure": "Years the customer has been with the bank (0 - 10)",
    "Balance": "Account balance",
    "NumOfProducts": "Number of bank products the customer uses (1 - 4)",
    "HasCrCard": "Has a credit card? (1 = yes, 0 = no)",
    "IsActiveMember": "Is an active member? (1 = yes, 0 = no)",
    "EstimatedSalary": "Estimated yearly salary",
    "Exited": "TARGET: did the customer leave the bank? (1 = left, 0 = stayed)",
}
print("Column meanings:")
for col, info in COLUMN_INFO.items():
    print(f"  {col:<16} {info}")

FEATURES = ["CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance",
            "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"]
print(f"\nTarget variable: {TARGET}")
print(f"Features ({len(FEATURES)}): {FEATURES}")

# --------------------------------------------------------------------------
# 2) Missing values and duplicates
# --------------------------------------------------------------------------
print("\n" + "=" * 60)
print("2) MISSING VALUES AND DUPLICATES")
print("=" * 60)
print("Missing values per column:")
print(df.isnull().sum())
print(f"\nDuplicate rows: {df.duplicated().sum()}")
print(f"Duplicate CustomerId: {df.duplicated(subset=['CustomerId']).sum()}")

# --------------------------------------------------------------------------
# 3) Target distribution
# --------------------------------------------------------------------------
print("\n" + "=" * 60)
print("3) TARGET DISTRIBUTION")
print("=" * 60)
counts = df[TARGET].value_counts().sort_index()
pct = (counts / len(df) * 100).round(2)
print(pd.DataFrame({"count": counts, "percent": pct}))

fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(["Stayed (0)", "Exited (1)"], counts.values,
              color=[STAY_COLOR, EXIT_COLOR], width=0.55)
for b, c, p in zip(bars, counts.values, pct.values):
    ax.text(b.get_x() + b.get_width() / 2, c + 100, f"{c}  ({p}%)", ha="center")
ax.set_title("Customers who stayed vs. customers who exited")
ax.set_ylabel("Number of customers")
ax.set_ylim(0, counts.max() * 1.15)
save(fig, "01_target_distribution.png")

# --------------------------------------------------------------------------
# 4) Categorical features vs Target  (churn rate per category)
# --------------------------------------------------------------------------
print("\n" + "=" * 60)
print("4) CATEGORICAL FEATURES vs TARGET (churn rate %)")
print("=" * 60)
cat_cols = ["Geography", "Gender", "NumOfProducts", "HasCrCard", "IsActiveMember", "Tenure"]
for col in cat_cols:
    table = df.groupby(col)[TARGET].agg(customers="count", churn_rate="mean")
    table["churn_rate"] = (table["churn_rate"] * 100).round(1)
    print(f"\n{col}:\n{table}")

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
overall = df[TARGET].mean() * 100
for ax, col in zip(axes.ravel(), cat_cols):
    rate = df.groupby(col)[TARGET].mean() * 100
    ax.bar(rate.index.astype(str), rate.values, color=EXIT_COLOR, width=0.6)
    ax.axhline(overall, color="gray", linestyle="--", linewidth=1)
    ax.text(len(rate) - 0.5, overall + 1, f"overall {overall:.1f}%", ha="right",
            color="gray", fontsize=9)
    ax.set_title(f"Churn rate by {col}")
    ax.set_ylabel("Churn rate (%)")
    ax.set_xlabel(col)
save(fig, "02_churn_rate_by_category.png")

# --------------------------------------------------------------------------
# 5) Numerical features vs Target
# --------------------------------------------------------------------------
print("\n" + "=" * 60)
print("5) NUMERICAL FEATURES vs TARGET (mean / median per group)")
print("=" * 60)
num_cols = ["CreditScore", "Age", "Balance", "EstimatedSalary"]
print(df.groupby(TARGET)[num_cols].agg(["mean", "median"]).round(1).T)

# Histograms: distribution of each numeric feature for the two groups
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
for ax, col in zip(axes.ravel(), num_cols):
    sns.histplot(data=df, x=col, hue=TARGET, palette=PALETTE, bins=30,
                 stat="density", common_norm=False, element="step", ax=ax)
    ax.set_title(f"Distribution of {col} (Stayed vs Exited)")
    ax.legend(title="", labels=["Exited", "Stayed"])
save(fig, "03_numeric_distributions.png")

# Box plots
fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
for ax, col in zip(axes, num_cols):
    sns.boxplot(data=df, x=TARGET, y=col, hue=TARGET, palette=PALETTE,
                legend=False, ax=ax, width=0.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Stayed", "Exited"])
    ax.set_xlabel("")
    ax.set_title(col)
save(fig, "04_numeric_boxplots.png")

# Churn rate by age group (age is the strongest numeric signal)
df["AgeGroup"] = pd.cut(df["Age"], bins=[17, 30, 40, 50, 60, 100],
                        labels=["18-30", "31-40", "41-50", "51-60", "60+"])
age_rate = df.groupby("AgeGroup", observed=True)[TARGET].mean() * 100
print("\nChurn rate by age group (%):")
print(age_rate.round(1))
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(age_rate.index.astype(str), age_rate.values, color=EXIT_COLOR, width=0.6)
for i, v in enumerate(age_rate.values):
    ax.text(i, v + 1, f"{v:.1f}%", ha="center")
ax.set_title("Churn rate by age group")
ax.set_ylabel("Churn rate (%)")
ax.set_ylim(0, age_rate.max() * 1.2)
save(fig, "05_churn_by_age_group.png")

# Zero balance vs non-zero balance
df["ZeroBalance"] = (df["Balance"] == 0).map({True: "Balance = 0", False: "Balance > 0"})
print("\nChurn rate by balance (zero / non-zero):")
print((df.groupby("ZeroBalance")[TARGET].mean() * 100).round(1))
df = df.drop(columns=["AgeGroup", "ZeroBalance"])

# --------------------------------------------------------------------------
# 6) Correlation matrix
# --------------------------------------------------------------------------
print("\n" + "=" * 60)
print("6) CORRELATION WITH TARGET")
print("=" * 60)
num_df = df.drop(columns=["RowNumber", "CustomerId", "Surname"]).copy()
num_df["Gender"] = num_df["Gender"].map({"Female": 0, "Male": 1})
num_df = pd.get_dummies(num_df, columns=["Geography"], dtype=int)
corr = num_df.corr()
print(corr[TARGET].drop(TARGET).sort_values(key=abs, ascending=False).round(3))

fig, ax = plt.subplots(figsize=(11, 9))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            vmin=-1, vmax=1, ax=ax, annot_kws={"size": 8})
ax.set_title("Correlation matrix (Gender: Male=1)")
save(fig, "06_correlation_matrix.png")

print("\nDone. All charts are in the 'figures/' folder.")
