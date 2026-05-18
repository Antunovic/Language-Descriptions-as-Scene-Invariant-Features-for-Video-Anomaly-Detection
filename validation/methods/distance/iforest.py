"""Isolation Forest.

Anomaly score = negative anomaly score from sklearn's IsolationForest, so
higher means more anomalous (i.e. easier to isolate).
"""

from sklearn.ensemble import IsolationForest


def score(train_emb, test_emb_coarse, test_emb_fine=None,
          n_estimators=200, max_samples=0.5, random_state=42):
    iso = IsolationForest(
        n_estimators=n_estimators,
        max_samples=max_samples,
        random_state=random_state,
        n_jobs=-1,
    )
    iso.fit(train_emb)
    coarse = -iso.score_samples(test_emb_coarse)
    fine = -iso.score_samples(test_emb_fine) if test_emb_fine is not None else None
    return coarse, fine
