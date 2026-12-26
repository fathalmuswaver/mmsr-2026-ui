import numpy as np

# Each definition maps the genre matrix G (n_tracks x n_genres, 0/1) to a gain matrix (n_tracks x n_tracks):
# row = query, column = candidate. Binary definitions give 0/1, graded ones give a gain in [0, 1].


def _overlap(G):
    return G @ G.T


def _jaccard(G):
    overlap = _overlap(G)
    sizes = G.sum(axis=1)
    union = sizes[:, None] + sizes[None, :] - overlap
    return np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)


def at_least_one_shared(G):
    return (_overlap(G) >= 1).astype(np.float32)


def at_least_two_shared(G):
    return (_overlap(G) >= 2).astype(np.float32)


def jaccard_threshold(G, tau=0.3):
    return (_jaccard(G) >= tau).astype(np.float32)


def jaccard_graded(G):
    return _jaccard(G).astype(np.float32)


def idf_weighted(G):
    n_tracks = len(G)
    idf = np.log(n_tracks / np.maximum(G.sum(axis=0), 1)).astype(np.float32)
    shared = (G * idf) @ G.T
    query_total = G @ idf
    return np.divide(shared, query_total[:, None], out=np.zeros_like(shared), where=query_total[:, None] > 0)


# name -> (gain function, threshold above which a gain counts as relevant for P@k, R@k and MRR@k)
DEFINITIONS = {
    "shared1": (at_least_one_shared, 0.0),
    "shared2": (at_least_two_shared, 0.0),
    "jaccard_thr": (jaccard_threshold, 0.0),
    "jaccard_graded": (jaccard_graded, 0.0),
    "idf": (idf_weighted, 0.0),
}


def gain_matrix(G, name):
    gain_fn, _ = DEFINITIONS[name]
    gains = gain_fn(G)
    np.fill_diagonal(gains, 0)
    return gains
