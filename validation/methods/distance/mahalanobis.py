"""Mahalanobis distance with Ledoit-Wolf shrinkage covariance estimate.

Anomaly score = squared Mahalanobis distance to the normal-data mean,
using a regularised precision matrix.
"""

import numpy as np
from sklearn.covariance import LedoitWolf


def _maha_scores(estimator, test_emb):
    delta = test_emb - estimator.location_
    return np.sum(np.dot(delta, estimator.precision_) * delta, axis=1)


def score(train_emb, test_emb_coarse, test_emb_fine=None):
    lw = LedoitWolf().fit(train_emb)
    coarse = _maha_scores(lw, test_emb_coarse)
    fine = _maha_scores(lw, test_emb_fine) if test_emb_fine is not None else None
    return coarse, fine
