import numpy as np
import matplotlib.pyplot as plt
import pyod
import scipy.io
import sklearn.model_selection
from pyod.models.ocsvm import OCSVM
from pyod.models.deep_svdd import DeepSVDD
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

# 1

# Asta imi face elementele liniar separabile
# X_train, X_test, y_train, y_test = pyod.utils.data.generate_data(
#     n_features=3,
#     contamination=0.15,
#     n_train=300,
#     n_test=200
#
# )
#
# ocsvm = OCSVM(kernel="rbf", contamination=0.15)
# # ocsvm = OCSVM(kernel="linear", contamination=0.15)
# ocsvm.fit(X_train)
# # train_scores = ocsvm.decision_scores_
# y_pred_train = ocsvm.predict(X_train)
# y_pred_test = ocsvm.predict(X_test)
# y_scores = ocsvm.decision_function(X_test)
# ba = balanced_accuracy_score(y_test, y_pred_test)
# roc = roc_auc_score(y_test, y_scores)
# print(f"Balanced accuracy: {ba}")
# print(f"ROC: {roc}")
#
#
# def plot_labels(ax, X, y, title):
#     ax.scatter(X[y == 0, 0], X[y == 0, 1], X[y == 0, 2], c='blue', label='Inlier')
#     ax.scatter(X[y == 1, 0], X[y == 1, 1], X[y == 1, 2], c='red', label='Outlier')
#     ax.set_title(title)
#     ax.legend()
#
#
# fig, axes = plt.subplots(2, 2, figsize=(16, 8), subplot_kw={"projection": "3d"})
# plt.suptitle("OCSVM")
# plot_labels(axes[0][0], X_train, y_train, "Ground truth train")
# plot_labels(axes[0][1], X_train, y_pred_train, f"Predicted train")
# plot_labels(axes[1][0], X_test, y_test, "Ground truth test")
# plot_labels(axes[1][1], X_test, y_pred_test, f"Predicted test")
# plt.tight_layout()
# plt.show()
#
# # DeepSVDD
#
# deep_svdd = DeepSVDD(contamination=0.15, n_features=3)
# # deep_svdd = DeepSVDD(contamination=0.15, n_features=3)
# deep_svdd.fit(X_train)
# y_pred_train = deep_svdd.predict(X_train)
# y_pred_test = deep_svdd.predict(X_test)
# y_scores = deep_svdd.decision_function(X_test)
# ba = balanced_accuracy_score(y_test, y_pred_test)
# roc = roc_auc_score(y_test, y_scores)
# print(f"Balanced accuracy: {ba}")
# print(f"ROC: {roc}")
#
#
# def plot_labels(ax, X, y, title):
#     ax.scatter(X[y == 0, 0], X[y == 0, 1], X[y == 0, 2], c='blue', label='Inlier')
#     ax.scatter(X[y == 1, 0], X[y == 1, 1], X[y == 1, 2], c='red', label='Outlier')
#     ax.set_title(title)
#     ax.legend()
#
#
# fig, axes = plt.subplots(2, 2, figsize=(16, 8), subplot_kw={"projection": "3d"})
# fig.suptitle("DeepSVDD")
# plot_labels(axes[0][0], X_train, y_train, "Ground truth train")
# plot_labels(axes[0][1], X_train, y_pred_train, f"Predicted train")
# plot_labels(axes[1][0], X_test, y_test, "Ground truth test")
# plot_labels(axes[1][1], X_test, y_pred_test, f"Predicted test")
# plt.tight_layout()
# plt.show()

# 2
# data = scipy.io.loadmat("cardio.mat")
# X = data["X"]
# Y = data["y"].ravel()
# X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(
#     X, Y, train_size=0.4
# )
#
# contamination = y_train.mean()
# nius = [0.01, 0.05, 0.2, 0.5, contamination]
# gammas = [0.01, 0.1, 1]
#
# grid = [
#     {"ocsvm__kernel": ["linear"],
#      "ocsvm__nu": nius},
#     {"ocsvm__kernel": ["rbf", "sigmoid", "poly"],  # astea folosesc gamma
#      "ocsvm__gamma": gammas,
#      "ocsvm__nu": nius},
# ]
#
# pipe = Pipeline([
#     ("scaler", StandardScaler()),
#     ("ocsvm", OneClassSVM()),
# ])
#
# # py = (-sk + 1)/2 => sk = -(2*py - 1)
# y_train_sk = 1 - 2 * y_train
# y_test_sk = 1 - 2 * y_test
#
# grid = GridSearchCV(
#     pipe,
#     grid,
#     scoring="balanced_accuracy",
#     n_jobs=-1,
# )
# grid.fit(X_train, y_train_sk)
#
# y_pred = grid.predict(X_test)
# ba = balanced_accuracy_score(y_test_sk, y_pred)
# print("Best params:", grid.best_params_)
# print(f"BA: {ba:.4f}")

# 3
data = scipy.io.loadmat("shuttle.mat")
X = data["X"]
Y = data["y"].ravel()

X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(
    X, Y, test_size=0.5)

mean = X_train.mean(axis=0)
std = X_train.std(axis=0)

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

contamination = y_train.mean()
n_features = X_train.shape[1]


def evaluate(model, name):
    model.fit(X_train)
    y_pred_test = model.predict(X_test)
    scores = model.decision_function(X_test)
    ba = balanced_accuracy_score(y_test, y_pred_test)
    roc = roc_auc_score(y_test, scores)
    print(f"{name}, BA = {ba:.4f}, ROC = {roc:.4f}")


evaluate(OCSVM(contamination=contamination), "OCSVM")


arhitecturi = {
    "DeepSVDD [128,64]": [128, 64],
    "DeepSVDD [64,32]": [64, 32],
    "DeepSVDD [128,64,32]": [128, 64, 32],
}

for name, arh in arhitecturi.items():
    model = DeepSVDD(
        n_features=n_features,
        hidden_neurons=arh,
        contamination=contamination,
        epochs=20,
    )
    evaluate(model, name)
