"""Family 2: Classic Biased Matrix Factorization / FunkSVD."""

from __future__ import annotations

import torch
import torch.nn as nn


class BiasedMF(nn.Module):
    """r_hat(u, i) = mu + b_u + b_i + p_u^T q_i."""

    def __init__(
        self,
        num_users: int,
        num_movies: int,
        global_mean: float,
        embedding_dim: int = 128,
    ) -> None:
        super().__init__()
        self.global_bias = nn.Parameter(torch.tensor(float(global_mean), dtype=torch.float32))
        self.user_bias = nn.Embedding(num_users, 1)
        self.movie_bias = nn.Embedding(num_movies, 1)
        self.user_emb = nn.Embedding(num_users, embedding_dim)
        self.movie_emb = nn.Embedding(num_movies, embedding_dim)

        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.movie_bias.weight)
        nn.init.normal_(self.user_emb.weight, mean=0.0, std=0.05)
        nn.init.normal_(self.movie_emb.weight, mean=0.0, std=0.05)

    def forward(
        self,
        user: torch.Tensor,
        movie: torch.Tensor,
        day: torch.Tensor | None = None,
        return_reg: bool = False,
    ):
        bu = self.user_bias(user).squeeze(-1)
        bi = self.movie_bias(movie).squeeze(-1)
        p_u = self.user_emb(user)
        q_i = self.movie_emb(movie)
        pred = self.global_bias + bu + bi + (p_u * q_i).sum(dim=-1)
        if return_reg:
            # Per-sample L2: each rating regularizes only the rows it touches
            factor_sq = (p_u.pow(2).sum(-1) + q_i.pow(2).sum(-1)).mean()
            bias_sq = (bu * bu + bi * bi).mean()
            return pred, factor_sq, bias_sq
        return pred
