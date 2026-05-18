"""Local Outlier Factor in novelty-detection mode.

Anomaly score = negative LOF score (so higher = more anomalous), computed
relative to the local density of normal training embeddings.
"""

from sklearn.neighbors import LocalOutlierFactor


def score(train_emb, test_emb_coarse, test_emb_fine=None, n_neighbors=20):
    lof = LocalOutlierFactor(n_neighbors=min(n_neighbors, len(train_emb)), novelty=True)
    lof.fit(train_emb)
    coarse = -lof.score_samples(test_emb_coarse)
    fine = -lof.score_samples(test_emb_fine) if test_emb_fine is not None else None
    return coarse, fine
