import warnings
warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

data = pd.read_csv("Churn_Modelling.csv")
data = data.drop(columns=["RowNumber", "CustomerId", "Surname"])
data = pd.get_dummies(data, drop_first=True)
x = data.drop(columns="Exited")
y = data["Exited"]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

lr = GridSearchCV(LogisticRegression(), {"C": [100, 1, 0.01, 0.001]}, cv=10)
lr.fit(x_train, y_train)

network = MLPClassifier(activation="logistic", solver="sgd", momentum=0, alpha=0,
                        max_iter=1000, random_state=42)
nn = GridSearchCV(network, {"hidden_layer_sizes": [2, 5, 10],
                            "learning_rate_init": [0.01, 0.1, 0.5]}, cv=10)
nn.fit(x_train, y_train)

print("Best Logistic Regression:", lr.best_params_)
print("Best Neural Network:", nn.best_params_)

comparison = pd.DataFrame(index=["accuracy", "precision", "recall", "f1", "roc_auc"])
roc = plt.figure().gca()

for name, model in [("Logistic Regression", lr), ("Neural Network", nn)]:
    prediction = model.predict(x_test)
    probability = model.predict_proba(x_test)[:, 1]
    comparison[name] = [accuracy_score(y_test, prediction),
                        precision_score(y_test, prediction),
                        recall_score(y_test, prediction),
                        f1_score(y_test, prediction),
                        roc_auc_score(y_test, probability)]

    RocCurveDisplay.from_predictions(y_test, probability, name=name, ax=roc)
    ConfusionMatrixDisplay.from_predictions(y_test, prediction,
                                            display_labels=["Stayed", "Exited"], colorbar=False,
                                            cmap="Blues" if name == "Logistic Regression" else "Oranges")
    plt.title(name + " - confusion matrix (test)")
    plt.savefig(name + " - confusion matrix.png", dpi=200, bbox_inches="tight")

print(comparison.round(3))

roc.plot([0, 1], [0, 1], "k--", label="Chance level (AUC = 0.5)")
roc.legend()
roc.figure.savefig("ROC curves.png")

lr_table = pd.DataFrame(lr.cv_results_)
lr_table["lambda"] = 1 / lr_table["param_C"].astype(float)
lr_table["cv_error"] = 1 - lr_table["mean_test_score"]

nn_table = pd.DataFrame(nn.cv_results_)
nn_table["learning_rate"] = nn_table["param_learning_rate_init"].astype(float)
nn_table["neurons"] = nn_table["param_hidden_layer_sizes"].astype(int)
nn_table["cv_error"] = 1 - nn_table["mean_test_score"]

_, (left, right) = plt.subplots(1, 2, figsize=(12, 4))
lr_table.plot(x="lambda", y="cv_error", logx=True, marker="o", ax=left,
              title="Logistic Regression")
sns.lineplot(nn_table, x="learning_rate", y="cv_error", hue="neurons", marker="o",
             palette="tab10", ax=right).set(title="Neural Network")
left.set_ylabel("cv_error")
plt.savefig("hyperparameters.png", bbox_inches="tight")

comparison.plot.bar(rot=0, figsize=(9, 5), title="Test set results")
for bars in plt.gca().containers:
    plt.bar_label(bars, fmt="%.2f")
plt.savefig("metrics.png")

plt.show()
