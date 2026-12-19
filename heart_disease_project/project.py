import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
from sklearn.metrics import confusion_matrix

# Symbols:
#   m = number of examples        n = number of features
#   x = features                  y = label (1 = disease, 0 = healthy)
#   θ = parameters                α = learning rate
#   λ = regularization parameter  k = number of neighbors


# =====================================================
# 1. Data
# =====================================================
data = pd.read_csv("heart.csv")
data = data.sample(frac=1, random_state=1)                      # mix the rows
data = pd.get_dummies(data, drop_first=True).astype(float)      # words to numbers

features = list(data.drop("HeartDisease", axis=1).columns)
X = data.drop("HeartDisease", axis=1).values
y = data["HeartDisease"].values
m, n = X.shape


# =====================================================
# 2. Feature normalization:  x = (x - μ) / σ
# =====================================================
μ = X.mean(axis=0)
σ = X.std(axis=0)
X = (X - μ) / σ
X1 = np.c_[np.ones(m), X]                                       # add x0 = 1


# =====================================================
# 3. K-Nearest Neighbor
#    d(a, b) = sqrt( Σ (a_j - b_j)² )
# =====================================================
def knn_predict(X_train, y_train, X_new, k):
    predictions = []
    for x in X_new:
        d = np.sqrt(((X_train - x) ** 2).sum(axis=1))           # distance
        nearest = np.argsort(d)[:k]                             # k nearest
        predictions.append(int(y_train[nearest].mean() >= 0.5))  # majority vote
    return np.array(predictions)


# =====================================================
# 4. Logistic Regression
# =====================================================
# Hypothesis:  hθ(x) = g(θᵀx),   g(z) = 1 / (1 + e^(-z))
def g(z):
    return 1 / (1 + np.exp(-z))


def h(θ, X):
    return g(X @ θ)


# Cost function:
# J(θ) = -(1/m) Σ [ y log hθ(x) + (1 - y) log(1 - hθ(x)) ] + (λ/2m) Σ θj²
def J(θ, X, y, λ):
    m = len(y)
    cost = -np.mean(y * np.log(h(θ, X)) + (1 - y) * np.log(1 - h(θ, X)))
    return cost + λ / (2 * m) * np.sum(θ[1:] ** 2)


# Gradient descent:  Repeat {
#   θ0 := θ0 - α (1/m) Σ (hθ(x) - y) x0
#   θj := θj (1 - αλ/m) - α (1/m) Σ (hθ(x) - y) xj
# }
def gradient_descent(X, y, λ, α=0.1):
    m = len(y)
    θ = np.zeros(X.shape[1])
    J_history = [J(θ, X, y, λ)]
    while True:
        gradient = X.T @ (h(θ, X) - y) / m
        temp = θ * (1 - α * λ / m) - α * gradient
        temp[0] = θ[0] - α * gradient[0]                        # no λ for θ0
        θ = temp                                                # update together
        J_history.append(J(θ, X, y, λ))
        if J_history[-2] - J_history[-1] < 0.000001:            # stop
            return θ, J_history


# Predict y = 1 if hθ(x) >= 0.5
def logistic_predict(θ, X):
    return (h(θ, X) >= 0.5).astype(int)


# =====================================================
# 5. Evaluation
# =====================================================
def accuracy(prediction, y):
    return (prediction == y).mean()


# K-fold cross-validation (5 folds)
# Every person is predicted once, when he is in the test fold
def cross_validation(method, value):
    prediction = np.zeros(m)
    for test in np.array_split(np.arange(m), 5):
        train = np.setdiff1d(np.arange(m), test)
        if method == "knn":
            prediction[test] = knn_predict(X[train], y[train], X[test], value)
        else:
            θ, _ = gradient_descent(X1[train], y[train], value)
            prediction[test] = logistic_predict(θ, X1[test])
    return prediction


# =====================================================
# 6. Try different k and λ
# =====================================================
k_list = [1, 3, 5, 7, 9, 11, 15, 21, 25]
knn_train, knn_cv = [], []
print("KNN")
print("k    train    cross-validation")
for k in k_list:
    knn_train.append(accuracy(knn_predict(X, y, X, k), y))
    knn_cv.append(accuracy(cross_validation("knn", k), y))
    print(k, "  %.3f    %.3f" % (knn_train[-1], knn_cv[-1]))

λ_list = [0, 0.1, 1, 10, 100, 1000]
log_train, log_cv = [], []
print()
print("Logistic Regression")
print("lambda   train    cross-validation")
for λ in λ_list:
    θ, _ = gradient_descent(X1, y, λ)
    log_train.append(accuracy(logistic_predict(θ, X1), y))
    log_cv.append(accuracy(cross_validation("logistic", λ), y))
    print(λ, "   %.3f    %.3f" % (log_train[-1], log_cv[-1]))


# =====================================================
# 7. Best results
# =====================================================
best_k = k_list[np.argmax(knn_cv)]
best_λ = λ_list[np.argmax(log_cv)]
print()
print("Best KNN: k = %d, accuracy = %.3f" % (best_k, max(knn_cv)))
print("Best Logistic Regression: lambda = %g, accuracy = %.3f" % (best_λ, max(log_cv)))

names = ["KNN", "Logistic Regression"]
θ, J_history = gradient_descent(X1, y, best_λ)                  # best model, all the data


# =====================================================
# 8. Confusion matrix and measures of the best KNN and the best Logistic Regression
# =====================================================
matrices = []
measures = []
for method, value in [("knn", best_k), ("logistic", best_λ)]:
    prediction = cross_validation(method, value)
    TN, FP, FN, TP = confusion_matrix(y, prediction).ravel()
    P = TP + FN
    N = FP + TN
    fp_rate = FP / N
    tp_rate = TP / P
    precision = TP / (TP + FP)
    recall = TP / P
    acc = (TP + TN) / (P + N)
    f_measure = 2 / (1 / precision + 1 / recall)
    matrices.append([TP, FP, FN, TN])
    measures.append([fp_rate, tp_rate, precision, recall, acc, f_measure])

measure_names = ["fp rate", "tp rate", "precision", "recall", "accuracy", "F-measure"]
for i in range(2):
    print()
    print(names[i], "  TP = %d  FP = %d  FN = %d  TN = %d" % tuple(matrices[i]))
    for j in range(6):
        print("  %s = %.3f" % (measure_names[j], measures[i][j]))


# =====================================================
# 9. Time after training (184 patients)
# =====================================================
start = time.perf_counter()
knn_predict(X[184:], y[184:], X[:184], best_k)
knn_time = time.perf_counter() - start

start = time.perf_counter()
logistic_predict(θ, X1[:184])
log_time = time.perf_counter() - start


# =====================================================
# 10. Pictures
# =====================================================
# 04 - KNN
plt.figure()
plt.plot(k_list, knn_train, marker="o", label="train")
plt.plot(k_list, knn_cv, marker="o", label="cross-validation")
plt.xlabel("k")
plt.ylabel("accuracy")
plt.title("KNN")
plt.legend()
plt.savefig("04_knn.png")

# 05 - J while the program learns
plt.figure()
plt.plot(J_history)
plt.xlabel("step")
plt.ylabel("J(θ)")
plt.title("Gradient descent (λ = %g)" % best_λ)
plt.savefig("05_training.png")

# 06 - Logistic Regression
plt.figure()
plt.plot(range(len(λ_list)), log_train, marker="o", label="train")
plt.plot(range(len(λ_list)), log_cv, marker="o", label="cross-validation")
plt.xticks(range(len(λ_list)), λ_list)
plt.xlabel("λ")
plt.ylabel("accuracy")
plt.title("Logistic Regression")
plt.legend()
plt.savefig("06_logistic.png")

# 07 - θ of each feature (full names, for example ST_Slope_Flat)
labels = features
order = np.argsort(θ[1:])                                       # θ0 is not a feature
plt.figure(figsize=(9, 6))
bars = plt.barh(range(n), θ[1:][order], tick_label=np.array(labels)[order])
plt.bar_label(bars, fmt="%.3f", padding=3)
plt.margins(x=0.15)
plt.xlabel("θ")
plt.title("Feature weights (λ = %g)" % best_λ)
plt.tight_layout()
plt.savefig("07_feature_weights.png")

# 08 - accuracy of the best KNN and the best Logistic Regression
best_train = [knn_train[k_list.index(best_k)], log_train[λ_list.index(best_λ)]]
best_cv = [max(knn_cv), max(log_cv)]
position = np.arange(2)
plt.figure()
bars = plt.bar(position - 0.2, best_train, width=0.4, label="train")
plt.bar_label(bars, fmt="%.3f")
bars = plt.bar(position + 0.2, best_cv, width=0.4, label="cross-validation")
plt.bar_label(bars, fmt="%.3f")
plt.xticks(position, names)
plt.ylim(0, 1.2)
plt.ylabel("accuracy")
plt.title("Accuracy")
plt.legend(loc="upper right")
plt.savefig("08_comparison.png")

# 09 - confusion matrix (True class: p, n     Hypothesized class: Y, N)
plt.figure(figsize=(10, 4.5))
for i in range(2):
    TP, FP, FN, TN = matrices[i]
    ax = plt.subplot(1, 2, i + 1)
    plt.imshow([[TP, FP], [FN, TN]], cmap="Blues")
    plt.text(0, 0, "True\nPositives\n%d" % TP, ha="center", va="center", color="white")
    plt.text(1, 0, "False\nPositives\n%d" % FP, ha="center", va="center")
    plt.text(0, 1, "False\nNegatives\n%d" % FN, ha="center", va="center")
    plt.text(1, 1, "True\nNegatives\n%d" % TN, ha="center", va="center", color="white")
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    plt.xticks([0, 1], ["p\nP = %d" % (TP + FN), "n\nN = %d" % (FP + TN)])
    plt.yticks([0, 1], ["Y", "N"])
    plt.xlabel("True class")
    plt.ylabel("Hypothesized class")
    plt.title(names[i], pad=30)
plt.tight_layout()
plt.savefig("09_confusion_matrix.png")

# 10 - measures
position = np.arange(6)
plt.figure(figsize=(9, 5))
bars = plt.bar(position - 0.2, measures[0], width=0.4, label="KNN")
plt.bar_label(bars, fmt="%.3f", fontsize=8)
bars = plt.bar(position + 0.2, measures[1], width=0.4, label="Logistic Regression")
plt.bar_label(bars, fmt="%.3f", fontsize=8)
plt.xticks(position, measure_names)
plt.ylim(0, 1.2)
plt.title("Measures (cross-validation)")
plt.legend(loc="upper right")
plt.savefig("10_metrics.png")

# 11 - time after training
plt.figure()
bars = plt.bar(names, [knn_time, log_time])
plt.bar_label(bars, fmt="%.6f s")
plt.yscale("log")
plt.ylabel("time (seconds, log scale)")
plt.title("Time after training")
plt.savefig("11_time.png")

plt.show()
