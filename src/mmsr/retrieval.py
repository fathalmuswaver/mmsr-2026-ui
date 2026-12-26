from pathlib import Path

import numpy as np


def l2_normalize(features):
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.where(norms == 0, 1, norms)


def cosine_topk(features, n, batch_size=1024):
    normed = l2_normalize(features)
    n_tracks = len(normed)
    indices = np.empty((n_tracks, n), dtype=np.int32)
    scores = np.empty((n_tracks, n), dtype=np.float32)

    for start in range(0, n_tracks, batch_size):
        stop = min(start + batch_size, n_tracks)
        sim = normed[start:stop] @ normed.T
        sim[np.arange(stop - start), np.arange(start, stop)] = -np.inf

        top = np.argpartition(-sim, n, axis=1)[:, :n]
        top_scores = np.take_along_axis(sim, top, axis=1)
        order = np.argsort(-top_scores, axis=1)
        indices[start:stop] = np.take_along_axis(top, order, axis=1)
        scores[start:stop] = np.take_along_axis(top_scores, order, axis=1)

    return indices, scores


def random_topk(n_tracks, n, seed=None):
    rng = np.random.default_rng(seed)
    indices = np.empty((n_tracks, n), dtype=np.int32)
    for q in range(n_tracks):
        candidates = rng.choice(n_tracks - 1, size=n, replace=False)
        indices[q] = candidates + (candidates >= q)
    return indices, np.zeros((n_tracks, n), dtype=np.float32)


def save_results(path, indices, scores, ids):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, indices=indices, scores=scores, ids=np.asarray(ids, dtype=str))


def load_results(path):
    data = np.load(path, allow_pickle=False)
    return data["indices"], data["scores"], data["ids"]
