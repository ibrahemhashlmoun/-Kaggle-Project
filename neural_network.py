"""
neural_network.py
=================
Algorithm 2: Neural Network for Bank Customer Churn prediction.

The ideas follow the lecture "Neural Networks: Representation" (intro_net-8.pdf):
  - Each neuron is a "logistic unit": a = g(theta^T x), g = sigmoid
  - Layers: Layer 1 = input layer (our 11 features)
            Hidden layer(s) = units a^(j) that learn their own new features
            Output layer = one unit h(x) = probability that the customer exits
  - Forward propagation (vectorized):
        z^(2) = Theta^(1) a^(1),   a^(2) = g(z^(2))   (add bias unit a0 = 1)
        z^(3) = Theta^(2) a^(2),   h(x) = a^(3) = g(z^(3))
  - If layer j has s_j units and layer j+1 has s_(j+1) units,
    Theta^(j) has dimension s_(j+1) x (s_j + 1).

The model is scikit-learn's MLPClassifier trained on the churn data.
Hyperparameters tried:
  hidden_layer_sizes : number of hidden layers and units per layer
  activation         : "logistic" (sigmoid, as in the slides) or "relu"
  learning_rate_init : learning rate (alpha) of the optimizer
  alpha              : L2 regularization strength (like 1/C in Logistic Regression)
  balance_train      : whether the minority class (Exited=1) is
                       over-sampled in the training data
plus a separate study of max_iter (number of training epochs).

Comparing experiments fairly:
  The training set is split into train (80%) and validation (20%).
  All experiments are scored on validation; only the best one is retrained on the
  full training set and evaluated ONCE on the testing set.

Run:
    python neural_network.py      (takes about 2-5 minutes)
Output:
    results/neural_network_results.csv
    results/nn_max_iter_results.csv
    results/nn_best_test_metrics.csv
    figures/nn_*.png
"""

import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix,
                             classification_report)
from sklearn.exceptions import ConvergenceWarning

from preprocessing import load_prepared_data, RANDOM_STATE

warnings.filterwarnings("ignore", category=ConvergenceWarning)
os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)


def evaluate(y_true, y_pred, y_prob):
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


def oversample(X, y):
    """Repeat random examples of the minority class (Exited = 1) until
    both classes have the same number of examples (only on training data)."""
    X, y = X.reset_index(drop=True), y.reset_index(drop=True)
    minority = y[y == 1].index
    majority = y[y == 0].index
    rng = np.random.RandomState(RANDOM_STATE)
    extra = rng.choice(minority, size=len(majority) - len(minority), replace=True)
    idx = np.concatenate([majority, minority, extra])
    rng.shuffle(idx)
    return X.loc[idx].reset_index(drop=True), y.loc[idx].reset_index(drop=True)


X_tr_bal, y_tr_bal = oversample(X_tr, y_tr)
print(f"After over-sampling the training part: {len(X_tr_bal)} rows, "
      f"churn ratio = {y_tr_bal.mean():.2f}")

print("\n" + "=" * 70)
print("MLPClassifier - hyperparameter experiments")
print("=" * 70)

hidden_options = [(5,), (10,), (20,), (10, 10), (20, 10)]
activations = ["logistic", "relu"]
learning_rates = [0.001, 0.01]
alphas = [0.0001, 0.01]
balance_options = [False, True]
MAX_ITER = 300

rows = []
exp_id = 0
total = (len(hidden_options) * len(activations) * len(learning_rates)
         * len(alphas) * len(balance_options))
for balance in balance_options:
    Xfit, yfit = (X_tr_bal, y_tr_bal) if balance else (X_tr, y_tr)
    for hidden in hidden_options:
        for act in activations:
            for lr in learning_rates:
                for alpha in alphas:
                    exp_id += 1
                    model = MLPClassifier(hidden_layer_sizes=hidden, activation=act,
                                          learning_rate_init=lr, alpha=alpha,
                                          max_iter=MAX_ITER, solver="adam",
                                          random_state=RANDOM_STATE)
                    start = time.time()
                    model.fit(Xfit, yfit)
                    train_time = time.time() - start

                    prob = model.predict_proba(X_val)[:, 1]
                    pred = model.predict(X_val)
                    row = {"experiment": exp_id, "hidden_layers": str(hidden),
                           "activation": act, "learning_rate": lr, "alpha": alpha,
                           "balance_train": balance, "epochs_used": model.n_iter_,
                           "train_time_s": round(train_time, 2)}
                    row.update(evaluate(y_val, pred, prob))
                    rows.append(row)
                    print(f"[{exp_id:>2}/{total}] hidden={str(hidden):<9} act={act:<8} "
                          f"lr={lr:<6} alpha={alpha:<6} balance={str(balance):<5} "
                          f"-> F1={row['f1']:.4f}  AUC={row['roc_auc']:.4f}")

results = pd.DataFrame(rows)
results.to_csv("results/neural_network_results.csv", index=False)

ranked = results.sort_values(["f1", "roc_auc"], ascending=False)
pd.set_option("display.width", 220)
print("\nTop 10 experiments on the validation set (sorted by F1):")
print(ranked.head(10).round(4).to_string(index=False))

# --- Chart: effect of architecture and activation ---
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
for ax, balance in zip(axes, [False, True]):
    sub = results[results["balance_train"] == balance]
    table = sub.groupby(["hidden_layers", "activation"])["f1"].max().unstack()
    table = table.loc[[str(h) for h in hidden_options]]
    x = np.arange(len(table))
    ax.bar(x - 0.2, table["logistic"], width=0.38, color="#257de0", label="logistic (sigmoid)")
    ax.bar(x + 0.2, table["relu"], width=0.38, color="#f47230", label="relu")
    ax.set_xticks(x)
    ax.set_xticklabels(table.index)
    ax.set_xlabel("hidden_layer_sizes")
    ax.set_title(f"Best validation F1 per architecture (balance_train={balance})")
axes[0].set_ylabel("Validation F1-score")
axes[1].legend(loc="lower right")
fig.tight_layout()
fig.savefig("figures/nn_effect_of_architecture.png")
plt.close(fig)

# --- Chart: effect of learning rate and alpha (average over the other settings) ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for ax, param in zip(axes, ["learning_rate", "alpha"]):
    table = results.groupby([param, "balance_train"])["f1"].mean().unstack()
    x = np.arange(len(table))
    ax.bar(x - 0.2, table[False], width=0.38, color="#257de0", label="balance_train=False")
    ax.bar(x + 0.2, table[True], width=0.38, color="#f47230", label="balance_train=True")
    ax.set_xticks(x)
    ax.set_xticklabels(table.index.astype(str))
    ax.set_xlabel(param)
    ax.set_title(f"Mean validation F1 by {param}")
axes[0].set_ylabel("Mean validation F1")
axes[1].legend(loc="lower right")
fig.tight_layout()
fig.savefig("figures/nn_effect_of_lr_alpha.png")
plt.close(fig)

# ==========================================================================
# Effect of max_iter (epochs) on the best configuration
# ==========================================================================
best = ranked.iloc[0]
best_hidden = eval(best["hidden_layers"])          # "(10, 10)" -> (10, 10)
best_balance = bool(best["balance_train"])
Xfit, yfit = (X_tr_bal, y_tr_bal) if best_balance else (X_tr, y_tr)
print(f"\nBest configuration: hidden={best_hidden}, activation={best['activation']}, "
      f"learning_rate={best['learning_rate']}, alpha={best['alpha']}, "
      f"balance_train={best_balance}")

print("\nEffect of max_iter on the best configuration:")
iter_rows = []
for max_iter in [5, 20, 50, 100, 200, 500]:
    model = MLPClassifier(hidden_layer_sizes=best_hidden, activation=best["activation"],
                          learning_rate_init=best["learning_rate"], alpha=best["alpha"],
                          max_iter=max_iter, random_state=RANDOM_STATE)
    model.fit(Xfit, yfit)
    prob = model.predict_proba(X_val)[:, 1]
    row = {"max_iter": max_iter, "epochs_used": model.n_iter_,
           "final_train_loss": model.loss_}
    row.update(evaluate(y_val, model.predict(X_val), prob))
    iter_rows.append(row)
iter_df = pd.DataFrame(iter_rows)
iter_df.to_csv("results/nn_max_iter_results.csv", index=False)
print(iter_df.round(4).to_string(index=False))

# Training loss curve (the cost J(Theta) going down during training)
curve_model = MLPClassifier(hidden_layer_sizes=best_hidden, activation=best["activation"],
                            learning_rate_init=best["learning_rate"], alpha=best["alpha"],
                            max_iter=500, random_state=RANDOM_STATE).fit(Xfit, yfit)
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(range(1, len(curve_model.loss_curve_) + 1), curve_model.loss_curve_,
        color="#257de0", linewidth=2)
ax.set_xlabel("Epoch (iteration)")
ax.set_ylabel("Training loss J(Theta)")
ax.set_title("Neural network training loss (best configuration)")
fig.tight_layout()
fig.savefig("figures/nn_loss_curve.png")
plt.close(fig)

# ==========================================================================
# Retrain the best configuration on the full training set -> evaluate on TEST
# ==========================================================================
X_full_fit, y_full_fit = (oversample(X_train_full, y_train_full) if best_balance
                          else (X_train_full, y_train_full))
final_model = MLPClassifier(hidden_layer_sizes=best_hidden, activation=best["activation"],
                            learning_rate_init=best["learning_rate"], alpha=best["alpha"],
                            max_iter=MAX_ITER, random_state=RANDOM_STATE)
final_model.fit(X_full_fit, y_full_fit)
test_prob = final_model.predict_proba(X_test)[:, 1]
test_pred = final_model.predict(X_test)
test_metrics = evaluate(y_test, test_pred, test_prob)

# Reference: scikit-learn default network (hidden=(100,), relu, lr=0.001, alpha=0.0001)
default_model = MLPClassifier(max_iter=MAX_ITER, random_state=RANDOM_STATE)
default_model.fit(X_train_full, y_train_full)
default_metrics = evaluate(y_test, default_model.predict(X_test),
                           default_model.predict_proba(X_test)[:, 1])

summary = pd.DataFrame([
    {"model": "Neural Network (default: hidden=(100,), relu)", **default_metrics},
    {"model": f"Neural Network (best: hidden={best_hidden}, {best['activation']}, "
              f"lr={best['learning_rate']}, alpha={best['alpha']}, "
              f"balance_train={best_balance})", **test_metrics},
])
summary.to_csv("results/nn_best_test_metrics.csv", index=False)
print("\nFINAL RESULT ON THE TEST SET")
print(summary.round(4).to_string(index=False))

# Show the weight-matrix dimensions (s_(j+1) x (s_j + 1) as in the slides)
print("\nWeight matrices of the final network:")
for j, (W, b) in enumerate(zip(final_model.coefs_, final_model.intercepts_), start=1):
    print(f"  Theta({j}): {W.shape[1]} x {W.shape[0] + 1}  (including the bias)")

print("\nClassification report (best model):")
print(classification_report(y_test, test_pred, target_names=["Stayed", "Exited"]))
cm = confusion_matrix(y_test, test_pred)
print("Confusion matrix [[TN, FP], [FN, TP]]:")
print(cm)

fig, ax = plt.subplots(figsize=(4.5, 4))
ax.imshow(cm, cmap="Oranges")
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
ax.set_title("Neural Network - confusion matrix (test)")
ax.grid(False)
fig.tight_layout()
fig.savefig("figures/nn_confusion_matrix.png")
plt.close(fig)

pd.DataFrame({"y_test": y_test, "nn_prob": test_prob}).to_csv(
    "results/nn_test_probabilities.csv", index=False)
print("\nDone. Results saved to 'results/' and charts to 'figures/'.")
