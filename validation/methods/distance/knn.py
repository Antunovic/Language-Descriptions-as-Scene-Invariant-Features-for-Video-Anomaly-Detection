"""K-Nearest Neighbors with cosine similarity.

Anomaly score = 1 - mean cosine similarity to the k closest normal training
embeddings. Higher score => more anomalous.
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


def _knn_scores(train_emb, test_emb, k=5):
    sims = cosine_similarity(test_emb, train_emb)
    k_actual = min(k, sims.shape[1])
    top_k = np.argpartition(sims, -k_actual, axis=1)[:, -k_actual:]
    rows = np.arange(sims.shape[0])[:, None]
    return 1.0 - np.mean(sims[rows, top_k], axis=1)


def score(train_emb, test_emb_coarse, test_emb_fine=None, k=5):
    coarse = _knn_scores(train_emb, test_emb_coarse, k=k)
    fine = _knn_scores(train_emb, test_emb_fine, k=k) if test_emb_fine is not None else None
    return coarse, fine
