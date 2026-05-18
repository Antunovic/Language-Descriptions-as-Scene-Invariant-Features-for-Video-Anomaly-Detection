"""Teacher-Student discrepancy.

A teacher autoencoder is trained on normal data, then frozen. A separate
student encoder is trained to mimic the teacher's encoder outputs.
Anomaly score = MSE between teacher and student latent representations.
"""

import gc
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ._common import Autoencoder, standardize


def score(train_emb, test_emb_coarse, test_emb_fine=None,
          bottleneck=128, lr=1e-3, epochs=500, batch_size=256, device=None):
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    train_norm, (test_coarse_n, test_fine_n), _, _ = standardize(
        train_emb, test_emb_coarse, test_emb_fine)
    input_dim = train_norm.shape[1]

    teacher = Autoencoder(input_dim, bottleneck).to(device)
    opt_t = torch.optim.Adam(teacher.parameters(), lr=lr)
    X = torch.FloatTensor(train_norm).to(device)
    loader = DataLoader(TensorDataset(X), batch_size=batch_size, shuffle=True)

    teacher.train()
    for _ in range(epochs // 2):
        for (batch,) in loader:
            opt_t.zero_grad()
            nn.functional.mse_loss(teacher(batch), batch).backward()
            opt_t.step()

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    student = nn.Sequential(
        nn.Linear(input_dim, input_dim // 2), nn.ReLU(),
        nn.Linear(input_dim // 2, bottleneck),
    ).to(device)
    opt_s = torch.optim.Adam(student.parameters(), lr=lr)

    student.train()
    for _ in range(epochs // 2):
        for (batch,) in loader:
            opt_s.zero_grad()
            with torch.no_grad():
                target = teacher.encoder(batch)
            nn.functional.mse_loss(student(batch), target).backward()
            opt_s.step()

    def _ts_scores(test_norm):
        student.eval()
        with torch.no_grad():
            x = torch.FloatTensor(test_norm).to(device)
            t_out = teacher.encoder(x)
            s_out = student(x)
            return ((t_out - s_out) ** 2).mean(dim=1).cpu().numpy()

    coarse = _ts_scores(test_coarse_n)
    fine = _ts_scores(test_fine_n) if test_fine_n is not None else None

    del teacher, student, X
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return coarse, fine
