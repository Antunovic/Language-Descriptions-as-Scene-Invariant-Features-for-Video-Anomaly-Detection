"""Vanilla bottleneck autoencoder.

Trains an autoencoder on normal embeddings; anomaly score = MSE between
input and its reconstruction.
"""

import gc
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ._common import Autoencoder, standardize, mse_per_sample


def score(train_emb, test_emb_coarse, test_emb_fine=None,
          bottleneck=256, lr=1e-3, epochs=300, batch_size=256,
          weight_decay=1e-5, device=None):
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    train_norm, (test_coarse_n, test_fine_n), _, _ = standardize(
        train_emb, test_emb_coarse, test_emb_fine)

    model = Autoencoder(train_norm.shape[1], bottleneck).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    X = torch.FloatTensor(train_norm).to(device)
    loader = DataLoader(TensorDataset(X), batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for (batch,) in loader:
            optimizer.zero_grad()
            nn.functional.mse_loss(model(batch), batch).backward()
            optimizer.step()
        scheduler.step()

    coarse = mse_per_sample(model, test_coarse_n, device)
    fine = mse_per_sample(model, test_fine_n, device) if test_fine_n is not None else None

    del model, X
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return coarse, fine
