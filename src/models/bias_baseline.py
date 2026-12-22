"""Family 1: Regularized Statistical Bias Baseline (r_hat = mu + b_u + b_i)."""

from __future__ import annotations

import torch
import torch.nn as nn


class BiasBaseline(nn.Module):
    """Global mean + User bias + Movie bias baseline model."""

    def __init__(self, num_users: int, num_movies: int, global_mean: float) -> None:
        super().__init__()
        self.global_bias = nn.Parameter(torch.tensor(float(global_mean), dtype=torch.float32))
        self.user_bias = nn.Embedding(num_users, 1)
        self.movie_bias = nn.Embedding(num_movies, 1)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.movie_bias.weight)

    def forward(
        self,
        user: torch.Tensor,
        movie: torch.Tensor,
        day: torch.Tensor | None = None,
        return_reg: bool = False,
    ):
        bu = self.user_bias(user).squeeze(-1)
        bi = self.movie_bias(movie).squeeze(-1)
        pred = self.global_bias + bu + bi
        if return_reg:
            # Per-sample L2 (frequency-proportional, like classic SGD regularization)
            zero = pred.new_zeros(())
            return pred, zero, (bu * bu + bi * bi).mean()
        return pred
