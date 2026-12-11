"""Cac do do danh gia phan cum."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Tinh Clustering Accuracy (ACC) bang thuat toan ghep cap Hungarian.

    Args:
        y_true (np.ndarray): Mang nhan that kich thuoc (N,).
        y_pred (np.ndarray): Mang nhan du doan kich thuoc (N,).

    Returns:
        float: Gia tri ACC trong doan [0.0, 1.0].
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) != len(y_pred):
        raise ValueError("y_true va y_pred phai co cung so phan tu.")

    _, t = np.unique(y_true, return_inverse=True)
    _, p = np.unique(y_pred, return_inverse=True)
    n = max(t.max(), p.max()) + 1
    W = np.zeros((n, n), dtype=np.float64)
    np.add.at(W, (p, t), 1)
    r, c = linear_sum_assignment(-W)
    return float(W[r, c].sum() / len(t))


def evaluate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    X: np.ndarray | None = None,
) -> dict[str, float]:
    """Tong hop bo do do phan cum co nhan (ACC, Error %, NMI, ARI) va noi tai (neu co X).

    Args:
        y_true (np.ndarray): Mang nhan that kich thuoc (N,).
        y_pred (np.ndarray): Mang nhan du doan kich thuoc (N,).
        X (np.ndarray | None): Ma tran dac trung (D, N). Neu duoc truyen, tinh them
            Silhouette, Davies-Bouldin va Calinski-Harabasz.

    Returns:
        dict[str, float]: Tu dien chua cac chi so danh gia.
    """
    acc = accuracy(y_true, y_pred)
    scores = {
        "acc": acc,
        "error": 100.0 * (1.0 - acc),
        "nmi": float(normalized_mutual_info_score(y_true, y_pred)),
        "ari": float(adjusted_rand_score(y_true, y_pred)),
    }
    if X is not None:
        X_samples = np.asarray(X, dtype=np.float64).T
        n_unique = len(np.unique(y_pred))
        if 1 < n_unique < len(y_pred):
            scores["silhouette"] = float(silhouette_score(X_samples, y_pred))
            scores["davies_bouldin"] = float(davies_bouldin_score(X_samples, y_pred))
            scores["calinski_harabasz"] = float(calinski_harabasz_score(X_samples, y_pred))
        else:
            scores["silhouette"] = float("nan")
            scores["davies_bouldin"] = float("nan")
            scores["calinski_harabasz"] = float("nan")
    return scores
