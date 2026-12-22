"""Family 3: GPU-friendly TimeSVD++ with ablation toggles (TimeMF, SVD++, TimeSVD++).

Implements Koren's (KDD 2008 / KDD 2009) Implicit Feedback and Temporal Dynamics:
    r_hat(u, i, t) = mu + b_u + alpha_u * dev_u(t) + b_i + b_{i, bin(t)} + b_day(t)
                     + (p_u + |N(u)|^{-1/2} sum_{j in N(u)} y_j)^T q_i
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn


class TimeSVDPlusPlus(nn.Module):
    """Unified Matrix Factorization supporting +Time (TimeMF), +Implicit (SVD++), and both (TimeSVD++)."""

    def __init__(
        self,
        num_users: int,
        num_movies: int,
        num_days: int,
        global_mean: float,
        embedding_dim: int = 96,
        num_time_bins: int = 30,
        beta: float = 0.4,
        use_time: bool = True,
        use_implicit: bool = True,
        user_mean_day: Optional[np.ndarray] = None,
        hist_movies: Optional[np.ndarray] = None,
        hist_lens: Optional[np.ndarray] = None,
    ) -> None:
        super().__init__()
        self.num_movies = num_movies
        self.num_days = max(num_days, 1)
        self.num_time_bins = num_time_bins
        self.beta = beta
        self.use_time = use_time
        self.use_implicit = use_implicit

        self.global_bias = nn.Parameter(torch.tensor(float(global_mean), dtype=torch.float32))
        self.user_bias = nn.Embedding(num_users, 1)
        self.movie_bias = nn.Embedding(num_movies, 1)
        self.user_emb = nn.Embedding(num_users, embedding_dim)
        self.movie_emb = nn.Embedding(num_movies, embedding_dim)

        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.movie_bias.weight)
        nn.init.normal_(self.user_emb.weight, mean=0.0, std=0.04)
        nn.init.normal_(self.movie_emb.weight, mean=0.0, std=0.04)

        if self.use_time:
            if user_mean_day is None:
                raise ValueError("user_mean_day array is required when use_time=True")
            self.register_buffer("user_mean_day", torch.from_numpy(user_mean_day.astype(np.float32)))
            self.user_alpha = nn.Embedding(num_users, 1)
            self.movie_time_bias = nn.Embedding(num_movies * num_time_bins, 1)
            self.day_bias = nn.Embedding(self.num_days + 1, 1)
            nn.init.zeros_(self.user_alpha.weight)
            nn.init.zeros_(self.movie_time_bias.weight)
            nn.init.zeros_(self.day_bias.weight)

        if self.use_implicit:
            if hist_movies is None or hist_lens is None:
                raise ValueError("hist_movies and hist_lens are required when use_implicit=True")
            # Store compact int16 history table in VRAM (~123 MB for 480k users x 128)
            hist_t, inv_t = self._implicit_buffers(hist_movies, hist_lens)
            # persistent=False: the history is data, not learned state (keeps checkpoints small
            # and lets the probe pass swap in a train+val history without state_dict mismatch)
            self.register_buffer("user_hist_movies", hist_t, persistent=False)
            self.register_buffer("user_inv_sqrt_len", inv_t, persistent=False)
            # padding_idx = num_movies maps padded slots to zero vector
            self.implicit_emb = nn.EmbeddingBag(
                num_embeddings=num_movies + 1,
                embedding_dim=embedding_dim,
                mode="sum",
                padding_idx=num_movies,
            )
            nn.init.normal_(self.implicit_emb.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                self.implicit_emb.weight[num_movies].zero_()

    @staticmethod
    def _implicit_buffers(hist_movies: np.ndarray, hist_lens: np.ndarray):
        inv_sqrt = np.where(
            hist_lens > 0,
            1.0 / np.sqrt(np.maximum(hist_lens.astype(np.float32), 1.0)),
            0.0,
        ).astype(np.float32)
        return (
            torch.from_numpy(hist_movies.astype(np.int16)),
            torch.from_numpy(inv_sqrt).unsqueeze(-1),
        )

    def set_implicit_history(self, hist_movies: np.ndarray, hist_lens: np.ndarray) -> None:
        """Replace N(u) (e.g. with train+val history before scoring probe)."""
        if not self.use_implicit:
            return
        hist_t, inv_t = self._implicit_buffers(hist_movies, hist_lens)
        dev = self.user_hist_movies.device
        self.user_hist_movies = hist_t.to(dev)
        self.user_inv_sqrt_len = inv_t.to(dev)

    def forward(
        self,
        user: torch.Tensor,
        movie: torch.Tensor,
        day: torch.Tensor,
        return_reg: bool = False,
    ):
        bu = self.user_bias(user).squeeze(-1)
        bi = self.movie_bias(movie).squeeze(-1)
        pred = self.global_bias + bu + bi
        bias_sq = bu * bu + bi * bi

        if self.use_time:
            day_clamped = day.clamp(0, self.num_days - 1)
            delta = day_clamped.float() - self.user_mean_day[user]
            # Scale by 0.1 so dev_u(t) sits in ~[-1.6, 1.6] for clean AdamW conditioning
            dev_u_t = torch.sign(delta) * (delta.abs() + 1e-6).pow(self.beta) * 0.1
            alpha_u = self.user_alpha(user).squeeze(-1)

            bin_idx = torch.div(day_clamped * self.num_time_bins, self.num_days, rounding_mode="floor")
            bin_idx = bin_idx.clamp(0, self.num_time_bins - 1)
            mt_idx = movie * self.num_time_bins + bin_idx

            b_it = self.movie_time_bias(mt_idx).squeeze(-1)
            b_t = self.day_bias(day_clamped).squeeze(-1)
            pred = pred + alpha_u * dev_u_t + b_it + b_t
            bias_sq = bias_sq + alpha_u * alpha_u + b_it * b_it + b_t * b_t

        p_u = self.user_emb(user)
        factor_sq = p_u.pow(2).sum(-1)
        if self.use_implicit:
            hist_m = self.user_hist_movies[user].long()
            imp_vec = self.implicit_emb(hist_m) * self.user_inv_sqrt_len[user]
            factor_sq = factor_sq + imp_vec.pow(2).sum(-1)
            p_u = p_u + imp_vec

        q_i = self.movie_emb(movie)
        factor_sq = factor_sq + q_i.pow(2).sum(-1)
        pred = pred + (p_u * q_i).sum(dim=-1)
        if return_reg:
            return pred, factor_sq.mean(), bias_sq.mean()
        return pred
