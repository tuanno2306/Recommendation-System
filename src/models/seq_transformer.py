"""Family 5: Causal Rating Transformer (SASRec-Rating) for sequential rating prediction.

Models each user's chronological history of (movie, past_rating) tokens with strict causal
self-attention, then combines the causal user state with the target movie embedding,
elapsed time gap (delta_days), and residual user/movie biases.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class CausalRatingTransformer(nn.Module):
    """Causal Transformer encoder over chronological rating sequences with residual biases."""

    NUM_DELTA_BUCKETS = 16

    def __init__(
        self,
        num_users: int,
        num_movies: int,
        global_mean: float,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        max_seq_len: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.num_movies = num_movies
        self.d_model = d_model
        self.max_seq_len = max_seq_len

        # Residual bias shortcut
        self.global_bias = nn.Parameter(torch.tensor(float(global_mean), dtype=torch.float32))
        self.user_bias = nn.Embedding(num_users, 1)
        self.movie_bias = nn.Embedding(num_movies + 1, 1, padding_idx=num_movies)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.movie_bias.weight)

        # History token embeddings (padding_idx = num_movies for movie, 0 for rating)
        self.hist_movie_emb = nn.Embedding(num_movies + 1, d_model, padding_idx=num_movies)
        self.hist_rating_emb = nn.Embedding(6, d_model, padding_idx=0)  # 0=pad, 1..5=stars
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        self.input_drop = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.out_norm = nn.LayerNorm(d_model)

        # Target movie & time-gap interaction head
        self.target_movie_emb = nn.Embedding(num_movies + 1, d_model, padding_idx=num_movies)
        self.delta_emb = nn.Embedding(self.NUM_DELTA_BUCKETS, 16)
        self.head = nn.Sequential(
            nn.Linear(d_model * 3 + 16, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

        nn.init.normal_(self.hist_movie_emb.weight, std=0.04)
        nn.init.normal_(self.target_movie_emb.weight, std=0.04)
        nn.init.normal_(self.hist_rating_emb.weight, std=0.04)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        with torch.no_grad():
            self.hist_movie_emb.weight[num_movies].zero_()
            self.target_movie_emb.weight[num_movies].zero_()
            self.hist_rating_emb.weight[0].zero_()

    @staticmethod
    def _bucketize_delta_days(delta_days: torch.Tensor) -> torch.Tensor:
        # Logarithmic bucketing of elapsed days into 0..15: floor(log2(delta + 1)) * 1.5
        log_d = torch.log1p(delta_days.float().clamp(min=0.0)) * 2.0
        return log_d.long().clamp(0, CausalRatingTransformer.NUM_DELTA_BUCKETS - 1)

    def encode_history(self, hist_movie: torch.Tensor, hist_rating: torch.Tensor) -> torch.Tensor:
        """Encode (B, L) history into causal hidden states (B, L, D).

        Uses strictly upper-triangular causal mask so right-padded sequences never produce
        all-masked softmax rows (prevents NaN even for zero-history cold users).
        """
        bsz, seq_len = hist_movie.shape
        pos = torch.arange(seq_len, device=hist_movie.device).unsqueeze(0)
        h = self.hist_movie_emb(hist_movie) + self.hist_rating_emb(hist_rating) + self.pos_emb(pos)
        h = self.input_drop(self.input_norm(h))

        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), device=hist_movie.device, dtype=torch.bool),
            diagonal=1,
        )
        out = self.encoder(h, mask=causal_mask, is_causal=True)
        return self.out_norm(out)

    def score_from_state(
        self,
        state: torch.Tensor,
        user: torch.Tensor,
        target_movie: torch.Tensor,
        delta_days: torch.Tensor,
    ) -> torch.Tensor:
        """Predict rating from causal state (..., D), user (...), target_movie (...), delta_days (...)."""
        q = self.target_movie_emb(target_movie)
        dt = self.delta_emb(self._bucketize_delta_days(delta_days))
        feats = torch.cat([state, q, state * q, dt], dim=-1)
        seq_delta = self.head(feats).squeeze(-1)
        base = self.global_bias + self.user_bias(user).squeeze(-1) + self.movie_bias(target_movie).squeeze(-1)
        return base + seq_delta

    def forward(
        self,
        user: torch.Tensor,
        hist_movie: torch.Tensor,
        hist_rating: torch.Tensor,
        target_movie: torch.Tensor,
        delta_days: torch.Tensor,
    ) -> torch.Tensor:
        """Parallel causal forward pass returning predictions of shape (B, L)."""
        seq_states = self.encode_history(hist_movie, hist_rating)  # (B, L, D)
        user_exp = user.unsqueeze(1).expand_as(target_movie)
        return self.score_from_state(seq_states, user_exp, target_movie, delta_days)
