"""Reconstruction-based normality modeling methods.

Each submodule exposes a `score(train_emb, test_emb_coarse, test_emb_fine=None)`
function returning `(coarse_scores, fine_scores)`.
"""

from . import ae, memae, denoising_ae, teacher_student

METHODS = {
    "ae": ae.score,
    "memae": memae.score,
    "denoising_ae": denoising_ae.score,
    "teacher_student": teacher_student.score,
}
