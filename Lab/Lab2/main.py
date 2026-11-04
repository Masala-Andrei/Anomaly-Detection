import numpy
import numpy as np
import scipy.io
import sklearn
from pyod.models import knn
import pyod.utils.data
import matplotlib.pyplot as plt
from pyod.models.knn import KNN
from pyod.models.lof import LOF
from pyod.models.combination import average, maximization


# 1) 1D
def leverage(X):
    H = X @ np.linalg.pinv(X.T @ X) @ X.T
    return np.diag(H)


a = 2
b = 1
noise = [(0, 0.5), (0, 2), (2, 0.5), (2, 2)]
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
axes = axes.flatten()
for i in range(len(noise)):
    mu, sigma_squared = noise[i]
    sigma = np.sqrt(sigma_squared)

    # x-uri normale
    x_normal = np.random.normal(0, 1, 50)
    y_normal = a * x_normal + b + np.random.normal(mu, sigma, 50)

    # high variance x
    x_hVar = np.random.normal(0, 5, 10)
    y_hVar = a * x_hVar + b + np.random.normal(mu, sigma, 10)

    # high noise x
    x_hNoi = np.random.normal(0, 1, 10)
    y_hNoi = a * x_hNoi + b + np.random.normal(mu, sigma * 5, 10)

    # high noise high var
    x_hBoth = np.random.normal(0, 5, 10)
    y_hBoth = a * x_hBoth + b + np.random.normal(mu, 5 * sigma, 10)

    x = np.concatenate([x_normal, x_hVar, x_hNoi, x_hBoth])
    y = np.concatenate([y_normal, y_hVar, y_hNoi, y_hBoth])

    X = np.column_stack([x, np.ones(len(x))])
    h = leverage(X)
    # Iau cele mai mari 10 pct de ex in rap cu lev score
    top = np.argsort(h)[-10:]

    ax = axes[i]
    ax.scatter(x_normal, y_normal, color="blue", label="Normal")
    ax.scatter(x_hVar, y_hVar, color="orange", label="High variance")
    ax.scatter(x_hNoi, y_hNoi, color="green", label="High Noise")
    ax.scatter(x_hBoth, y_hBoth, color="purple", label="High Both")
    ax.scatter(x[top], y[top], color="red", label="Top Levrage")
    line = np.linspace(x.min(), x.max(), 100)
    ax.plot(line, a * line + b)

    ax.set_title(f"mu = {mu},  sigma_sq = {sigma_squared}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

axes[0].legend()
plt.tight_layout()
plt.show()

# TODO: 2D

# 2)
# X_train, X_test, Y_train, Y_test = pyod.utils.data.generate_data_clusters(n_train=400, n_test=200, n_clusters=2,
#                                                                      contamination=0.1, n_features=2)
# k_neigh = KNN(n_neighbors=7, contamination=0.1)
# k_neigh.fit(X_train)
# pred_train = k_neigh.predict(X_train)
# pred_test = k_neigh.predict(X_test)
#
# def plot_labels(ax, X, y, title):
#     ax.scatter(X[y == 0, 0], X[y == 0, 1], c='blue', label='Inlier')
#     ax.scatter(X[y == 1, 0], X[y == 1, 1], c='red', label='Outlier')
#     ax.set_title(title)
#     ax.legend()
#
# for k in [3, 5, 7, 10, 15]:
#     model = KNN(n_neighbors=k, contamination=0.1)
#     model.fit(X_train)
#     pred_train = model.predict(X_train)
#     pred_test = model.predict(X_test)
#
#     ba_train = sklearn.metrics.balanced_accuracy_score(Y_train, pred_train)
#     ba_test = sklearn.metrics.balanced_accuracy_score(Y_test, pred_test)
#     print(f"k = {k:3f}, BA train = {ba_train:.3f}, BA test = {ba_test:.3f}")
#
#     fig, axes = plt.subplots(2, 2, figsize=(16, 8))
#     fig.suptitle(f"KNN, n_neighbors = {k}")
#     plot_labels(axes[0][0], X_train, Y_train, "Ground truth train")
#     plot_labels(axes[0][1], X_train, pred_train, f"Predicted train")
#     plot_labels(axes[1][0], X_test, Y_test, "Ground truth test")
#     plot_labels(axes[1][1], X_test, pred_test, f"Predicted test")
#     plt.tight_layout()
#     plt.show()
#
#
# # 3)
#
# X, _ = pyod.utils.data.make_blobs(
#     n_samples=[200, 100],
#     centers=[(-10, -10), (10, 10)],
#     cluster_std=[2, 6],
#     n_features=2,
# )
#
# for k in [5, 10, 20, 40]:
#     knn = KNN(n_neighbors=k, contamination=0.07)
#     knn.fit(X)
#     lof = LOF(n_neighbors=k, contamination=0.07)
#     lof.fit(X)
#
#     fig, axes = plt.subplots(1, 2, figsize=(12, 5))
#     plot_labels(axes[0], X, knn.labels_, f"KNN (n_neighbors={k})")
#     plot_labels(axes[1], X, lof.labels_, f"LOF (n_neighbors={k})")
#     plt.tight_layout()
#     plt.show()

# 4)
# data = scipy.io.loadmat("cardio.mat")
# X = data["X"]
# y = data["y"].ravel()
# contamination = y.mean()
# print(f"Contaminare: {contamination}")
#
# X_train, X_test, y_train, y_test = sklearn.model_selection.train_test_split(X, y, test_size=0.3, stratify=y)
# X_train, X_test = pyod.utils.standardizer(X_train, X_test)
#
# n_neighbors_list = np.linspace(30, 120, 10, dtype=int)
# train_scores = np.zeros((X_train.shape[0], len(n_neighbors_list)))
# test_scores = np.zeros((X_test.shape[0], len(n_neighbors_list)))
#
# for i, k in enumerate(n_neighbors_list):
#     model = KNN(n_neighbors=k, contamination=contamination)
#     # model = LOF(n_neighbors=k, contamination=contamination)
#     model.fit(X_train)
#
#     ba_tr = sklearn.metrics.balanced_accuracy_score(y_train, model.labels_)
#     ba_te = sklearn.metrics.balanced_accuracy_score(y_test, model.predict(X_test))
#     print(f"n_neighbors={k:3f}, BA train: {ba_tr:.3f}, BA test: {ba_te:.3f}")
#
#     train_scores[:, i] = model.decision_scores_
#     test_scores[:, i] = model.decision_function(X_test)
#
# train_scores_norm, test_scores_norm = pyod.utils.utility.standardizer(train_scores, test_scores)
#
# for name, combine in [("Average", average), ("Maximization", maximization)]:
#     comb_train = combine(train_scores_norm)
#     comb_test = combine(test_scores_norm)
#     threshold = np.quantile(comb_train, 1 - contamination)
#     pred_train = (comb_train > threshold).astype(int)
#     pred_test = (comb_test > threshold).astype(int)
#
#     print(f"\n{name}: threshold = {threshold:.3f}")
#     print(f"BA train: {sklearn.metrics.balanced_accuracy_score(y_train, pred_train):.3f}")
#     print(f"BA test: {sklearn.metrics.balanced_accuracy_score(y_test, pred_test):.3f}")
