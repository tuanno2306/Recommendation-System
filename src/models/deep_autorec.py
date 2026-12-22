"""Family 4: Deep User-Based AutoEncoder for Collaborative Filtering (DeepAutoRec).

Inspired by Sedhain et al. (WWW 2015) and Kuchaiev & Ginsburg (NVIDIA, 2017):
  - Input: sparse user rating vector (length = num_movies), mean-centered on observed entries.
  - Symmetric deep SELU encoder-decoder with strong bottleneck dropout.
  - Trained with Masked MSE Loss + Dense Re-feeding in trainer.py.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class DeepAutoRec(nn.Module):
    """Deep SELU AutoEncoder reconstructing dense user rating profiles."""

    def __init__(
        self,
        num_movies: int,
        global_mean: float,
        hidden_dims: Sequence[int] = (512, 256),
        dropout: float = 0.70,
    ) -> None:
        super().__init__()
        self.num_movies = num_movies
        self.register_buffer("global_mean", torch.tensor(float(global_mean), dtype=torch.float32))

        dims = [num_movies] + list(hidden_dims)
        enc_layers = []
        for in_d, out_d in zip(dims[:-1], dims[1:]):
            lin = nn.Linear(in_d, out_d)
            nn.init.kaiming_normal_(lin.weight, nonlinearity="linear")
            nn.init.zeros_(lin.bias)
            enc_layers.append(lin)
            enc_layers.append(nn.SELU())
        self.encoder = nn.Sequential(*enc_layers)
        self.bottleneck_drop = nn.Dropout(p=dropout)

        dec_dims = list(reversed(dims))
        dec_layers = []
        for idx, (in_d, out_d) in enumerate(zip(dec_dims[:-1], dec_dims[1:])):
            lin = nn.Linear(in_d, out_d)
            nn.init.kaiming_normal_(lin.weight, nonlinearity="linear")
            nn.init.zeros_(lin.bias)
            dec_layers.append(lin)
            if idx < len(dec_dims) - 2:
                dec_layers.append(nn.SELU())
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct ratings (B, num_movies) from observed/refed rating profile x."""
        obs_mask = (x > 0).to(x.dtype)
        x_centered = (x - self.global_mean) * obs_mask
        z = self.encoder(x_centered)
        z = self.bottleneck_drop(z)
        out = self.decoder(z) + self.global_mean
        return out
