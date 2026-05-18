"""Shared building blocks for reconstruction-based methods."""

import torch
import torch.nn as nn


class Autoencoder(nn.Module):
    """Symmetric bottleneck autoencoder shared by AE / Denoising-AE / Teacher."""

    def __init__(self, input_dim, bottleneck_dim):
        super().__init__()
        mid1 = input_dim // 2
        mid2 = max(bottleneck_dim * 2, bottleneck_dim + 64)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, mid1), nn.BatchNorm1d(mid1), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(mid1, mid2), nn.BatchNorm1d(mid2), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(mid2, bottleneck_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, mid2), nn.BatchNorm1d(mid2), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(mid2, mid1), nn.BatchNorm1d(mid1), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(mid1, input_dim),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def standardize(train_emb, *test_arrays):
    """Z-score using train statistics, applied to train + any test arrays.

    Returns (train_norm, [test_norm_1, test_norm_2, ...], mean, std).
    """
    mean = train_emb.mean(0)
    std = train_emb.std(0) + 1e-8
    train_norm = (train_emb - mean) / std
    test_norms = [(t - mean) / std if t is not None else None for t in test_arrays]
    return train_norm, test_norms, mean, std


def mse_per_sample(model, embeddings, device):
    """Forward pass + per-sample reconstruction MSE."""
    model.eval()
    with torch.no_grad():
        x = torch.FloatTensor(embeddings).to(device)
        recon = model(x)
        return ((x - recon) ** 2).mean(dim=1).cpu().numpy()
