"""One-Class SVM with RBF kernel.

Anomaly score = negative decision function value of a one-class SVM trained
on normal embeddings only.
"""

from sklearn.svm import OneClassSVM


def score(train_emb, test_emb_coarse, test_emb_fine=None, nu=0.05, kernel="rbf", gamma="scale"):
    svm = OneClassSVM(nu=nu, kernel=kernel, gamma=gamma)
    svm.fit(train_emb)
    coarse = -svm.score_samples(test_emb_coarse)
    fine = -svm.score_samples(test_emb_fine) if test_emb_fine is not None else None
    return coarse, fine
