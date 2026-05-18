"""Distance-based normality modeling methods.

Each submodule exposes a `score(train_emb, test_emb_coarse, test_emb_fine=None)`
function returning `(coarse_scores, fine_scores)`.
"""

from . import knn, mahalanobis, lof, ocsvm, iforest, normalizing_flow

METHODS = {
    "knn": knn.score,
    "mahalanobis": mahalanobis.score,
    "lof": lof.score,
    "ocsvm": ocsvm.score,
    "iforest": iforest.score,
    "normalizing_flow": normalizing_flow.score,
}
