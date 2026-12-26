import numpy as np
import pandas as pd


def _discounts(k):
    return 1 / np.log2(np.arange(2, k + 2))


def precision_at_k(relevant):
    return relevant.mean(axis=1)


def recall_at_k(relevant, n_relevant):
    return np.divide(relevant.sum(axis=1), n_relevant, out=np.full(len(relevant), np.nan), where=n_relevant > 0)


def mrr_at_k(relevant):
    first = relevant.argmax(axis=1)
    return np.where(relevant.any(axis=1), 1 / (first + 1), 0.0)


def ndcg_at_k(retrieved_gains, ideal_gains):
    discounts = _discounts(retrieved_gains.shape[1])
    dcg = retrieved_gains @ discounts
    idcg = ideal_gains @ discounts
    return np.divide(dcg, idcg, out=np.full(len(dcg), np.nan), where=idcg > 0)


def ideal_gains(gains, k):
    top = -np.partition(-gains, k - 1, axis=1)[:, :k]
    return -np.sort(-top, axis=1)


def coverage_at_k(indices, k, n_tracks):
    return np.unique(indices[:, :k]).size / n_tracks


def pop_at_k(indices, k, popularity):
    return popularity[indices[:, :k]].mean(axis=1)


def evaluate(indices, gains, popularity, k, threshold=0.0):
    retrieved_gains = np.take_along_axis(gains, indices[:, :k], axis=1)
    relevant = retrieved_gains > threshold
    n_relevant = (gains > threshold).sum(axis=1)

    return pd.DataFrame({
        "precision": precision_at_k(relevant),
        "recall": recall_at_k(relevant, n_relevant),
        "mrr": mrr_at_k(relevant),
        "ndcg": ndcg_at_k(retrieved_gains, ideal_gains(gains, k)),
        "pop": pop_at_k(indices, k, popularity),
        "n_relevant": n_relevant,
    })
