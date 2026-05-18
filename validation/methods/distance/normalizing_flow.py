"""Normalizing Flow (RealNVP) likelihood-based anomaly scoring.

PCA-reduces embeddings, trains a RealNVP on normal data, and uses the
negative log-likelihood under the learned density as the anomaly score.
"""

import gc
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.decomposition import PCA


class RealNVP(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, num_layers=4):
        super().__init__()
        self.masks = []
        for i in range(num_layers):
            mask = torch.ones(input_dim)
            mask[::2] = 0 if i % 2 == 0 else 1
            self.masks.append(mask)
            setattr(self, f"s_net_{i}", nn.Sequential(
                nn.Linear(input_dim, hidden_dim), nn.Tanh(),
                nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
                nn.Linear(hidden_dim, input_dim)))
            setattr(self, f"t_net_{i}", nn.Sequential(
                nn.Linear(input_dim, hidden_dim), nn.Tanh(),
                nn.Linear(hidden_dim, hidden_dim), nn.Tanh(),
                nn.Linear(hidden_dim, input_dim)))

    def forward(self, x):
        log_det = torch.zeros(x.shape[0], device=x.device)
        for i in range(len(self.masks)):
            mask = self.masks[i].to(x.device)
            x_masked = x * mask
            s = getattr(self, f"s_net_{i}")(x_masked) * (1 - mask)
            t = getattr(self, f"t_net_{i}")(x_masked) * (1 - mask)
            s = torch.clamp(s, -5, 5)
            x = x * mask + (1 - mask) * (x * torch.exp(s) + t)
            log_det += s.sum(dim=1)
        return x, log_det

    def log_prob(self, x):
        z, log_det = self.forward(x)
        log_pz = -0.5 * (z ** 2).sum(dim=1) - 0.5 * z.shape[1] * np.log(2 * np.pi)
        return log_pz + log_det


def score(train_emb, test_emb_coarse, test_emb_fine=None,
          pca_dim=256, num_layers=4, hidden_dim=256, lr=5e-4, epochs=500,
          batch_size=256, device=None):
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    pca = PCA(n_components=min(pca_dim, train_emb.shape[1], train_emb.shape[0]))
    train_pca = pca.fit_transform(train_emb)
    mean, std = train_pca.mean(0), train_pca.std(0) + 1e-8
    train_norm = (train_pca - mean) / std

    model = RealNVP(train_norm.shape[1], hidden_dim=hidden_dim, num_layers=num_layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    X = torch.FloatTensor(train_norm).to(device)
    loader = DataLoader(TensorDataset(X), batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for (batch,) in loader:
            optimizer.zero_grad()
            (-model.log_prob(batch).mean()).backward()
            optimizer.step()

    def _nll(test_emb):
        t_pca = pca.transform(test_emb)
        t_norm = (t_pca - mean) / std
        model.eval()
        with torch.no_grad():
            return -model.log_prob(torch.FloatTensor(t_norm).to(device)).cpu().numpy()

    coarse = _nll(test_emb_coarse)
    fine = _nll(test_emb_fine) if test_emb_fine is not None else None

    del model, X
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return coarse, fine
