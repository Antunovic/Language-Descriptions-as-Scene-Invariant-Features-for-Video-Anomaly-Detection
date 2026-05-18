"""
Normality modeling methods for video anomaly detection.

Each method exposes a `score(train_emb, test_emb_coarse, test_emb_fine=None)`
function that returns `(coarse_scores, fine_scores)` numpy arrays.

Subpackages:
    distance        - distance/density-based methods (KNN, Mahalanobis, LOF,
                      OC-SVM, Isolation Forest, Normalizing Flow)
    reconstruction  - reconstruction-based methods (AE, MemAE, Denoising AE,
                      Teacher-Student)
"""

from . import distance, reconstruction
