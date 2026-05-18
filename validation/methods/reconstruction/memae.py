"""Memory-augmented autoencoder.

Encodes the input, addresses a learnable memory bank by soft attention, and
decodes from the attention-weighted memory readout. Trained with MSE
reconstruction plus an entropy regulariser to encourage sparse memory usage.
"""

import gc
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class MemAE(nn.Module):
    def __init__(self, input_dim, bottleneck_dim, memory_slots=100):
        super().__init__()
        mid = input_dim // 2
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, mid), nn.ReLU(),
            nn.Linear(mid, bottleneck_dim),
        )
        self.memory = nn.Parameter(torch.randn(memory_slots, bottleneck_dim))
        nn.init.kaiming_uniform_(self.memory)
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, mid), nn.ReLU(),
            nn.Linear(mid, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        att = torch.softmax(torch.mm(z, self.memory.t()), dim=1)
        z_hat = torch.mm(att, self.memory)
        return self.decoder(z_hat), att


def _memae_scores(model, embeddings, device):
    model.eval()
    with torch.no_grad():
        x = torch.FloatTensor(embeddings).to(device)
        recon, _ = model(x)
        return ((x - recon) ** 2).mean(dim=1).cpu().numpy()


def score(train_emb, test_emb_coarse, test_emb_fine=None,
          bottleneck=128, memory_slots=100, lr=1e-3, epochs=200,
          batch_size=256, entropy_weight=2e-4, device=None):
    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    mean, std = train_emb.mean(0), train_emb.std(0) + 1e-8
    train_norm = (train_emb - mean) / std
    test_coarse_n = (test_emb_coarse - mean) / std
    test_fine_n = (test_emb_fine - mean) / std if test_emb_fine is not None else None

    model = MemAE(train_norm.shape[1], bottleneck, memory_slots).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    X = torch.FloatTensor(train_norm).to(device)
    loader = DataLoader(TensorDataset(X), batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for (batch,) in loader:
            optimizer.zero_grad()
            recon, att = model(batch)
            recon_loss = nn.functional.mse_loss(recon, batch)
            ent_loss = -entropy_weight * (att * torch.log(att + 1e-12)).sum(dim=1).mean()
            (recon_loss + ent_loss).backward()
            optimizer.step()

    coarse = _memae_scores(model, test_coarse_n, device)
    fine = _memae_scores(model, test_fine_n, device) if test_fine_n is not None else None

    del model, X
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return coarse, fine
