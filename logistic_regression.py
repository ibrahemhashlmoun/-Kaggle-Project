"""
logistic_regression.py
======================
Algorithm 1: Logistic Regression for Bank Customer Churn prediction.

The ideas follow the lecture "Logistic Regression" (logistic_regression-4.pdf):
  - Hypothesis   : h(x) = g(theta^T x),  g(z) = 1 / (1 + e^(-z))   (sigmoid)
  - Prediction   : y = 1 if h(x) >= 0.5,  y = 0 if h(x) < 0.5
  - Cost function: J(theta) = -(1/m) * sum[ y*log(h(x)) + (1-y)*log(1-h(x)) ]
  - Training     : gradient descent
                   repeat { theta_j := theta_j - alpha * (1/m) * sum((h(x) - y) * x_j) }

The model is scikit-learn's LogisticRegression.
Hyperparameters tried:
  C            : inverse of regularization strength
  max_iter     : maximum number of optimization iterations
  class_weight : None or "balanced"

How experiments are compared (to be fair):
  The training set is split again into  train (80%)  and  validation (20%).
  Every experiment is trained on "train" and scored on "validation".
  Only the best setting is then retrained on the full training set and
  evaluated ONCE on the testing set.

Run:
    python logistic_regression.py
Output:
    results/logistic_regression_results.csv   (all sklearn experiments)
    results/lr_best_test_metrics.csv          (final test result)
    figures/lr_*.png                          (charts)
"""

import os
import time
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report)
from sklearn.exceptions import ConvergenceWarning
import warnings

from preprocessing import load_prepared_data, RANDOM_STATE

# A small max_iter on purpose does not converge - we want to see that, so hide the warning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)


def evaluate(y_true, y_pred, y_prob):
    """Classification metrics used for every experiment."""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_prob),
    }


# ==========================================================================
# Load data (prepared by preprocessing.py)
# ==========================================================================
X_train_full, X_test, y_train_full, y_test = load_prepared_data()
X_tr, X_val, y_tr, y_val = train_test_split(
    X_train_full, y_train_full, test_size=0.2,
    random_state=RANDOM_STATE, stratify=y_train_full)

print(f"Train: {len(X_tr)} | Validation: {len(X_val)} | Test: {len(X_test)}")
print(f"Number of features (n): {X_tr.shape[1]}")


# ==========================================================================
# Logistic Regression with different hyperparameters
# ==========================================================================
# C            : inverse of regularization strength (small C = strong regularization)
# max_iter     : maximum number of optimization iterations
# class_weight : None = all examples equal;
#                "balanced" = give the minority class (Exited = 1) more weight
print("\n" + "=" * 70)
print("LogisticRegression - hyperparameter experiments")
print("=" * 70)

C_values = [0.0001, 0.001, 0.01, 0.1, 1, 10, 100]
# lbfgs converges in only ~6 iterations on standardized data,
# so very small values are needed to see the effect of stopping early
max_iter_values = [1, 2, 3, 5, 10, 100, 1000]
class_weights = [None, "balanced"]

rows = []
exp_id = 0
for cw in class_weights:
    for C in C_values:
        for max_iter in max_iter_values:
            exp_id += 1
            model = LogisticRegression(C=C, max_iter=max_iter, class_weight=cw,
                                       solver="lbfgs", random_state=RANDOM_STATE)
            start = time.time()
            model.fit(X_tr, y_tr)
            train_time = time.time() - start

            prob = model.predict_proba(X_val)[:, 1]
            pred = model.predict(X_val)
            row = {"experiment": exp_id, "C": C, "max_iter": max_iter,
                   "class_weight": str(cw), "n_iter_used": int(model.n_iter_[0]),
                   "train_time_s": round(train_time, 4)}
            row.update(evaluate(y_val, pred, prob))
            rows.append(row)

results = pd.DataFrame(rows)
results.to_csv("results/logistic_regression_results.csv", index=False)
pd.set_option("display.width", 200)
print(results.round(4).to_string(index=False))

# --- Effect of C (max_iter = 1000) ---
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
for ax, cw in zip(axes, ["None", "balanced"]):
    sub = results[(results["class_weight"] == cw) & (results["max_iter"] == 1000)]
    for metric in ["accuracy", "precision", "recall", "f1", "roc_auc"]:
        ax.plot(sub["C"], sub[metric], marker="o", linewidth=2, label=metric)
    ax.set_xscale("log")
    ax.set_xlabel("C (log scale)")
    ax.set_title(f"Effect of C  (max_iter=1000, class_weight={cw})")
axes[0].set_ylabel("Validation score")
axes[1].legend(loc="lower right")
fig.tight_layout()
fig.savefig("figures/lr_effect_of_C.png")
plt.close(fig)

# --- Effect of max_iter (C = 1) ---
fig, ax = plt.subplots(figsize=(7, 4.5))
for cw, color in [("None", "#257de0"), ("balanced", "#f47230")]:
    sub = results[(results["class_weight"] == cw) & (results["C"] == 1)]
    ax.plot(sub["max_iter"].astype(str), sub["f1"], marker="o", linewidth=2,
            color=color, label=f"class_weight={cw}")
ax.set_xlabel("max_iter")
ax.set_ylabel("Validation F1-score")
ax.set_title("Effect of max_iter on F1 (C = 1)")
ax.legend()
fig.tight_layout()
fig.savefig("figures/lr_effect_of_max_iter.png")
plt.close(fig)

# ==========================================================================
# Best setting -> retrain on the full training set -> evaluate on TEST
# ==========================================================================
# We choose by F1 because the data is imbalanced (only ~20% churn):
# accuracy alone would reward a model that predicts "stayed" for everyone.
# Ties are broken by the larger max_iter (a converged model is preferred)
ranked = results.sort_values(["f1", "roc_auc", "max_iter"], ascending=False)
best = ranked.iloc[0]
cw_best = None if best["class_weight"] == "None" else best["class_weight"]
print("\n" + "=" * 70)
print("Top 5 experiments on the validation set (sorted by F1):")
print(ranked.head(5).round(4).to_string(index=False))
print(f"\nBest: C={best['C']}, max_iter={int(best['max_iter'])}, class_weight={best['class_weight']}")

final_model = LogisticRegression(C=best["C"], max_iter=int(best["max_iter"]),
                                 class_weight=cw_best, random_state=RANDOM_STATE)
final_model.fit(X_train_full, y_train_full)
test_prob = final_model.predict_proba(X_test)[:, 1]
test_pred = final_model.predict(X_test)
test_metrics = evaluate(y_test, test_pred, test_prob)

# Also: the default model (C=1, max_iter=100, no class weight) on test, for reference
default_model = LogisticRegression(random_state=RANDOM_STATE).fit(X_train_full, y_train_full)
default_metrics = evaluate(y_test, default_model.predict(X_test),
                           default_model.predict_proba(X_test)[:, 1])

summary = pd.DataFrame([
    {"model": "Logistic Regression (default: C=1, max_iter=100)", **default_metrics},
    {"model": f"Logistic Regression (best: C={best['C']}, max_iter={int(best['max_iter'])}, "
              f"class_weight={best['class_weight']})", **test_metrics},
])
summary.to_csv("results/lr_best_test_metrics.csv", index=False)

print("\nFINAL RESULT ON THE TEST SET")
print(summary.round(4).to_string(index=False))
print("\nClassification report (best model):")
print(classification_report(y_test, test_pred, target_names=["Stayed", "Exited"]))

cm = confusion_matrix(y_test, test_pred)
print("Confusion matrix [[TN, FP], [FN, TP]]:")
print(cm)
fig, ax = plt.subplots(figsize=(4.5, 4))
ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=14)
ax.set_xticks([0, 1])
ax.set_xticklabels(["Stayed", "Exited"])
ax.set_yticks([0, 1])
ax.set_yticklabels(["Stayed", "Exited"])
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
ax.set_title("Logistic Regression - confusion matrix (test)")
ax.grid(False)
fig.tight_layout()
fig.savefig("figures/lr_confusion_matrix.png")
plt.close(fig)

# Save test probabilities for the final comparison
pd.DataFrame({"y_test": y_test, "lr_prob": test_prob}).to_csv(
    "results/lr_test_probabilities.csv", index=False)
print("\nDone. Results saved to 'results/' and charts to 'figures/'.")
