"""
compare_models.py
=================
Final comparison between Logistic Regression and the Neural Network on the TEST set.
Run this after logistic_regression.py and neural_network.py.

Run:
    python compare_models.py
Output:
    results/final_comparison.csv
    figures/compare_metrics.png
    figures/compare_roc_curves.png
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

lr = pd.read_csv("results/lr_best_test_metrics.csv")
nn = pd.read_csv("results/nn_best_test_metrics.csv")
table = pd.concat([lr, nn], ignore_index=True)
table.to_csv("results/final_comparison.csv", index=False)

pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 90)
print("FINAL COMPARISON ON THE TEST SET (2000 customers)")
print(table.round(4).to_string(index=False))

# Summary of how many experiments were run
lr_all = pd.read_csv("results/logistic_regression_results.csv")
nn_all = pd.read_csv("results/neural_network_results.csv")
print(f"\nLogistic Regression experiments: {len(lr_all)} | "
      f"best validation F1 = {lr_all['f1'].max():.4f}")
print(f"Neural Network experiments:      {len(nn_all)} | "
      f"best validation F1 = {nn_all['f1'].max():.4f}")

# --- Bar chart: tuned models side by side ---
metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
best_lr = lr.iloc[-1]
best_nn = nn.iloc[-1]
x = np.arange(len(metrics))
fig, ax = plt.subplots(figsize=(9, 4.8))
b1 = ax.bar(x - 0.2, best_lr[metrics].astype(float), width=0.38, color="#257de0",
            label="Logistic Regression (tuned)")
b2 = ax.bar(x + 0.2, best_nn[metrics].astype(float), width=0.38, color="#f47230",
            label="Neural Network (tuned)")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01,
                f"{b.get_height():.2f}", ha="center", fontsize=9)
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.set_ylim(0, 1.05)
ax.set_ylabel("Test score")
ax.set_title("Tuned Logistic Regression vs. tuned Neural Network (test set)")
ax.legend(loc="upper right")
fig.tight_layout()
fig.savefig("figures/compare_metrics.png")
plt.close(fig)

# --- ROC curves ---
lr_prob = pd.read_csv("results/lr_test_probabilities.csv")
nn_prob = pd.read_csv("results/nn_test_probabilities.csv")
fig, ax = plt.subplots(figsize=(6, 5.5))
for df, col, name, color in [(lr_prob, "lr_prob", "Logistic Regression", "#257de0"),
                             (nn_prob, "nn_prob", "Neural Network", "#f47230")]:
    fpr, tpr, _ = roc_curve(df["y_test"], df[col])
    auc = roc_auc_score(df["y_test"], df[col])
    ax.plot(fpr, tpr, linewidth=2, color=color, label=f"{name} (AUC = {auc:.3f})")
ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="Random guess")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate (Recall)")
ax.set_title("ROC curves on the test set")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig("figures/compare_roc_curves.png")
plt.close(fig)

print("\nCharts saved: figures/compare_metrics.png, figures/compare_roc_curves.png")
