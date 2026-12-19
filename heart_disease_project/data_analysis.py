import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Data analysis: pictures of the data (run this before project.py)
data = pd.read_csv("heart.csv")
print("people:", len(data), "  columns:", data.shape[1])
print("missing values:", int(data.isnull().sum().sum()))
print("Cholesterol = 0:", int((data["Cholesterol"] == 0).sum()), "people")
print("RestingBP = 0:  ", int((data["RestingBP"] == 0).sum()), "person")

numeric = ["Age", "RestingBP", "Cholesterol", "MaxHR", "Oldpeak"]
categories = ["Sex", "ChestPainType", "FastingBS", "RestingECG", "ExerciseAngina", "ST_Slope"]


# 1. How many sick and how many healthy?
counts = data["HeartDisease"].value_counts().sort_index()
plt.figure()
bars = plt.bar(["healthy (0)", "sick (1)"], counts.values, color=["tab:blue", "tab:red"])
plt.bar_label(bars)
plt.ylabel("number of people")
plt.title("Target: HeartDisease")
plt.savefig("01_target_distribution.png")


# 2. Percent of sick people in each category
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for ax, col in zip(axes.flat, categories):
    rate = data.groupby(col)["HeartDisease"].mean() * 100
    bars = ax.bar(rate.index.astype(str), rate.values, color="tab:red")
    ax.bar_label(bars, fmt="%.0f%%")
    ax.set_ylim(0, 110)
    ax.set_title(col)
    ax.set_ylabel("% sick")
fig.suptitle("Heart disease rate in each category")
fig.tight_layout()
fig.savefig("02_disease_by_category.png")


# 3. Numeric columns (healthy vs sick)
fig, axes = plt.subplots(2, 3, figsize=(13, 7))
for ax, col in zip(axes.flat, numeric):
    ax.hist(data[data["HeartDisease"] == 0][col], bins=20, alpha=0.6, label="healthy")
    ax.hist(data[data["HeartDisease"] == 1][col], bins=20, alpha=0.6, label="sick", color="tab:red")
    ax.set_title(col)
    ax.legend()
axes.flat[-1].axis("off")
fig.suptitle("Numeric columns")
fig.tight_layout()
fig.savefig("03_numeric_distributions.png")

plt.show()
