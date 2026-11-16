import numpy as np
import numpy.random
import scipy.io
import sklearn
from pyod.models import iforest, dif, loda
import pyod.utils.data
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore', message=".*pin_memory.*")

# # 1
# X, _ = sklearn.datasets.make_blobs(
#     n_samples=500,
#     n_features=2
# )
# projections = numpy.random.multivariate_normal(mean=[0, 0], cov=np.eye(2), size=5)
# for i in range(5):
#     projections[i] = projections[i] / np.linalg.norm(projections[i])
#
# test_data = np.random.uniform(low=-3, high=3, size=(500, 2))
#
# bins = 10
# scores = np.zeros(len(test_data))
#
# for proj in projections:
#     X_proj = X @ proj
#     test_proj = test_data @ proj
#
#     counts, edges = np.histogram(X_proj, bins=bins, range=(X_proj.min() - 1, X_proj.max() + 1))
#     probabilities = counts / len(X)
#
#     bin_idx = np.digitize(test_proj, edges) - 1
#     for j in range(len(test_data)):
#         if 0 <= bin_idx[j] < bins:
#             scores[j] += probabilities[bin_idx[j]]
#
# scores = scores / 5
#
# plt.figure(figsize=(9, 6))
# plt.scatter(test_data[:, 0], test_data[:, 1], c=scores, cmap='viridis')
# plt.colorbar(label='mean probability')
# plt.tight_layout()
# plt.show()
#
# # Mai multe binuri
# bins = [5, 10, 20, 50]
#
# fig, axes = plt.subplots(1, len(bins), figsize=(22, 5))
# for k in range(len(bins)):
#     bin = bins[k]
#     scores = np.zeros(len(test_data))
#
#     for proj in projections:
#         X_proj = X @ proj
#         test_proj = test_data @ proj
#
#         counts, edges = np.histogram(X_proj, bins=bin, range=(X_proj.min() - 1, X_proj.max() + 1))
#         probabilities = counts / len(X)
#
#         bin_idx = np.digitize(test_proj, edges) - 1
#         for j in range(len(test_data)):
#             if 0 <= bin_idx[j] < bin:
#                 scores[j] += probabilities[bin_idx[j]]
#
#     scores = scores / 5
#
#     sc = axes[k].scatter(test_data[:, 0], test_data[:, 1], c=scores, cmap='viridis')
#     axes[k].set_title(f'bins = {bin}')
#     plt.colorbar(sc, ax=axes[k], label='mean probability')
#
# plt.tight_layout()
# plt.show()


# 2
def plot_scores_2d(ax, X_train, X_test, scores, title):
    sc = ax.scatter(X_test[:, 0], X_test[:, 1], c=scores, cmap="viridis")
    ax.scatter(X_train[:, 0], X_train[:, 1], c="red")
    ax.set_title(title)
    plt.colorbar(sc, ax=ax, label="anomaly score")


def plot_scores_3d(ax, X_train, X_test, scores, title):
    sc = ax.scatter(X_test[:, 0], X_test[:, 1], X_test[:, 2], c=scores, cmap="viridis")
    ax.scatter(X_train[:, 0], X_train[:, 1], X_train[:, 2], c="red")
    ax.set_title(title)
    plt.colorbar(sc, ax=ax, label="anomaly score")

X, _ = pyod.utils.data.make_blobs(
    n_samples=[500, 500],
    n_features=2,
    centers=[(10, 0), (0, 10)],
    cluster_std=1.0
)
test_data = np.random.uniform(low=-10, high=20, size=(1000, 2))
#
#
# iForest = iforest.IForest(contamination=0.02)
# iForest.fit(X)
# y_test_scores_if = iForest.decision_function(test_data)
#
#
# diForest = dif.DIF(contamination=0.02)
# diForest.fit(X)
# y_test_scores_dif = diForest.decision_function(test_data)
#
# Loda = loda.LODA(contamination=0.02)
# Loda.fit(X)
# y_test_scores_loda = Loda.decision_function(test_data)
#
#
# fig, axes = plt.subplots(1, 3, figsize=(18, 6))
# plot_scores_2d(axes[0], X, test_data, y_test_scores_if, f"Isolation Forest")
# plot_scores_2d(axes[1], X, test_data, y_test_scores_dif, f"Deep Isolation Forest")
# plot_scores_2d(axes[2], X, test_data, y_test_scores_loda, f"LODA")
# plt.tight_layout()
# plt.show()
#
#
# # 5 -------------------
hidden_neurons = [(64, 32), (500, 500), (1024, 512)]
bins = [2, 5, 20]
fig, axes = plt.subplots(2, 3, figsize=(24, 10))


for i, neurons in enumerate(hidden_neurons):
    diForest = dif.DIF(contamination=0.02, hidden_neurons=neurons)
    diForest.fit(X)
    y_test_scores_dif = diForest.decision_function(test_data)
    plot_scores_2d(axes[0][i], X, test_data, y_test_scores_dif, f"DIF hidden = {neurons}")

for i, bins in enumerate(bins):
    Loda = loda.LODA(contamination=0.02, n_bins=bins)
    Loda.fit(X)
    y_test_scores_loda = Loda.decision_function(test_data)
    plot_scores_2d(axes[1][i], X, test_data, y_test_scores_loda, f"LODA n_bins = {bins}")

plt.tight_layout()
plt.show()


# 3D case
# X, _ = pyod.utils.data.make_blobs(
#     n_features=3,
#     n_samples=[500, 500],
#     cluster_std=1.0,
#     centers=[(0, 10, 0), (10, 0, 10)]
# )
# test_data = np.random.uniform(low=-10, high=20, size=(1000, 3))
#
# iForest = iforest.IForest(contamination=0.02)
# iForest.fit(X)
# y_test_scores_if = iForest.decision_function(test_data)
#
# diForest = dif.DIF(contamination=0.02)
# diForest.fit(X)
# y_test_scores_dif = diForest.decision_function(test_data)
#
# loda = loda.LODA(contamination=0.02)
# loda.fit(X)
# y_test_scores_loda = loda.decision_function(test_data)
#
# fig, axes = plt.subplots(1, 3, figsize=(18, 6), subplot_kw={'projection': '3d'})
# plot_scores_3d(axes[0], X, test_data, y_test_scores_if, 'Isolation Forest')
# plot_scores_3d(axes[1], X, test_data, y_test_scores_dif, 'Deep Isolation Forest')
# plot_scores_3d(axes[2], X, test_data, y_test_scores_loda, 'LODA')
# plt.tight_layout()
# plt.show()

# 3
# data = scipy.io.loadmat("shuttle.mat")
# X = data['X']
# y = data['y'].ravel()
# print(X)
#
#
# results = {
#     'IForest': {'ba': [], 'auc': []},
#     'LODA': {'ba': [], 'auc': []},
#     'DIF': {'ba': [], 'auc': []},
# }
#
# for i in range(5):
#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, train_size=0.6
#     )
#     mean = X_train.mean(axis=0)
#     std = X_train.std(axis=0)
#
#     X_train = (X_train - mean) / std
#     X_test = (X_test - mean) / std
#
#     contamination = y_train.mean()
#
#     # IForest
#     iForest = iforest.IForest(contamination=contamination)
#     iForest.fit(X)
#     y_pred = iForest.predict(X_test)
#     y_scores = iForest.decision_function(X_test)
#     ba = balanced_accuracy_score(y_test, y_pred)
#     auc = roc_auc_score(y_test, y_scores)
#     results['IForest']['ba'].append(ba)
#     results['IForest']['auc'].append(auc)
#
#     # DIF
#     diForest = dif.DIF(contamination=contamination)
#     diForest.fit(X)
#     y_pred = diForest.predict(X_test)
#     y_scores = diForest.decision_function(X_test)
#     ba = balanced_accuracy_score(y_test, y_pred)
#     auc = roc_auc_score(y_test, y_scores)
#     results['DIF']['ba'].append(ba)
#     results['DIF']['auc'].append(auc)
#
#     # LODA
#     loda = loda.LODA(contamination=contamination)
#     loda.fit(X)
#     y_pred = loda.predict(X_test)
#     y_scores = loda.decision_function(X_test)
#     ba = balanced_accuracy_score(y_test, y_pred)
#     auc = roc_auc_score(y_test, y_scores)
#     results['LODA']['ba'].append(ba)
#     results['LODA']['auc'].append(auc)
#
# for name, metrics in results:
#     print(f"{name} : BA: {metrics['ba']:.4f}")
#     print(f"ROC AUC: {metrics['auc']:.4f}")
