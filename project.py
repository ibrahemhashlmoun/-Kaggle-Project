import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
def cross_validation(method, value):
    results = []
    for test in np.array_split(np.arange(m), 5):
        train = np.setdiff1d(np.arange(m), test)
        if method == "knn":
            prediction = knn_predict(X[train], y[train], X[test], value)
        else:
            θ, _ = gradient_descent(X1[train], y[train], value)
            prediction = logistic_predict(θ, X1[test])
        results.append(accuracy(prediction, y[test]))
    return np.mean(results)


# =====================================================
# 6. Try different k and λ
# =====================================================
k_list = [1, 3, 5, 7, 9, 11, 15, 21, 25]
knn_train, knn_cv = [], []
print("KNN")
print("k    train    cross-validation")
for k in k_list:
    knn_train.append(accuracy(knn_predict(X, y, X, k), y))
    knn_cv.append(cross_validation("knn", k))
    print(k, "  %.3f    %.3f" % (knn_train[-1], knn_cv[-1]))

λ_list = [0, 0.1, 1, 10, 100, 1000]
log_train, log_cv = [], []
print()
print("Logistic Regression")
print("lambda   train    cross-validation")
for λ in λ_list:
    θ, _ = gradient_descent(X1, y, λ)
    log_train.append(accuracy(logistic_predict(θ, X1), y))
    log_cv.append(cross_validation("logistic", λ))
    print(λ, "   %.3f    %.3f" % (log_train[-1], log_cv[-1]))


# =====================================================
# 7. Best results
# =====================================================
best_k = k_list[np.argmax(knn_cv)]
best_λ = λ_list[np.argmax(log_cv)]
print()
print("Best KNN: k = %d, accuracy = %.3f" % (best_k, max(knn_cv)))
print("Best Logistic Regression: lambda = %g, accuracy = %.3f" % (best_λ, max(log_cv)))


# =====================================================
# 8. Compare the best KNN and the best Logistic Regression
# =====================================================
names = ["KNN (k = %d)" % best_k, "Logistic Regression (λ = %g)" % best_λ]
best_train = [knn_train[np.argmax(knn_cv)], log_train[np.argmax(log_cv)]]
best_cv = [max(knn_cv), max(log_cv)]

# Time: train on 4 folds, then predict the other fold
folds = np.array_split(np.arange(m), 5)
test = folds[0]
train = np.setdiff1d(np.arange(m), test)

start = time.perf_counter()
θ, _ = gradient_descent(X1[train], y[train], best_λ)
log_training_time = time.perf_counter() - start

start = time.perf_counter()
knn_predict(X[train], y[train], X[test], best_k)
knn_time = time.perf_counter() - start

start = time.perf_counter()
logistic_predict(θ, X1[test])
log_time = time.perf_counter() - start

training_times = [0, log_training_time]                 # KNN has no training step
predict_times = [knn_time, log_time]

print()
print("Comparison")
for name, train_acc, cv_acc, t_train, t_predict in zip(names, best_train, best_cv, training_times, predict_times):
    print(name)
    print("  train accuracy:            %.1f%%" % (100 * train_acc))
    print("  cross-validation accuracy: %.1f%%" % (100 * cv_acc))
    print("  training time:             %.6f seconds" % t_train)
    print("  time after training:       %.6f seconds (%d patients)" % (t_predict, len(test)))
print("Higher accuracy:", names[np.argmax(best_cv)])
print("Faster after training:", names[np.argmin(predict_times)])

short = ["KNN", "Logistic Regression"]
position = np.arange(2)

plt.figure()
bars = plt.bar(position - 0.2, best_train, width=0.4, label="train")
plt.bar_label(bars, fmt="%.3f")                         # write the computed value
bars = plt.bar(position + 0.2, best_cv, width=0.4, label="cross-validation")
plt.bar_label(bars, fmt="%.3f")
plt.xticks(position, short)
plt.ylim(0, 1)
plt.ylabel("accuracy")
plt.title("Accuracy")
plt.legend(loc="lower right")
plt.savefig("comparison.png")

plt.figure()
bars = plt.bar(short, predict_times)
plt.bar_label(bars, fmt="%.6f s")
plt.yscale("log")
plt.ylabel("time (seconds, log scale)")
plt.title("Time after training")
plt.savefig("time.png")


# =====================================================
# 9. Plots
# =====================================================
plt.figure()
plt.plot(k_list, knn_train, marker="o", label="train")
plt.plot(k_list, knn_cv, marker="o", label="cross-validation")
plt.xlabel("k")
plt.ylabel("accuracy")
plt.title("KNN")
plt.legend()
plt.savefig("knn.png")

plt.figure()
plt.plot(range(len(λ_list)), log_train, marker="o", label="train")
plt.plot(range(len(λ_list)), log_cv, marker="o", label="cross-validation")
plt.xticks(range(len(λ_list)), λ_list)
plt.xlabel("λ")
plt.ylabel("accuracy")
plt.title("Logistic Regression")
plt.legend()
plt.savefig("logistic.png")

θ, J_history = gradient_descent(X1, y, best_λ)
plt.figure()
plt.plot(J_history)
plt.xlabel("step")
plt.ylabel("J(θ)")
plt.title("Gradient descent (λ = %g)" % best_λ)
plt.savefig("training.png")

plt.show()
