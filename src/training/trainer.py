"""Shared training & evaluation utilities (pointwise, AutoRec, and sequential loops)."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.data.loaders import (
    CausalSequenceBatcher,
    NetflixDatasetBundle,
    SplitArrays,
    TensorRatingBatcher,
    UserCSRBatcher,
)
from src.training.metrics import compute_regression_metrics


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def reset_peak_vram() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def get_peak_vram_mb() -> float:
    if torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    return 0.0


def _prepare_dirs(output_dir: Path) -> Tuple[Path, Path, Path]:
    dirs = (output_dir / "checkpoints", output_dir / "predictions", output_dir / "metrics")
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    return dirs


def _split_indptr(split: SplitArrays, num_users: int) -> np.ndarray:
    """CSR offsets of a user-sorted split (val / probe are saved sorted by user)."""
    if len(split) > 1 and not bool(np.all(np.diff(split.user) >= 0)):
        raise ValueError("Evaluation split must be sorted by user_idx.")
    indptr = np.zeros(num_users + 1, dtype=np.int64)
    np.cumsum(np.bincount(split.user, minlength=num_users), out=indptr[1:])
    return indptr


def _finalize_run(
    model_name: str,
    model: nn.Module,
    bundle: NetflixDatasetBundle,
    output_dir: Path,
    val_preds: np.ndarray,
    probe_preds: np.ndarray,
    history: List[Dict[str, Any]],
    best_epoch: int,
    total_sec: float,
    inf_sec: float,
    clip_min: float,
    clip_max: float,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    _, pred_dir, metric_dir = _prepare_dirs(output_dir)
    val_metrics = compute_regression_metrics(bundle.val.rating, val_preds, clip_min, clip_max)
    probe_metrics = compute_regression_metrics(bundle.probe.rating, probe_preds, clip_min, clip_max)
    np.save(pred_dir / f"{model_name}_val.npy", val_preds.astype(np.float32))
    np.save(pred_dir / f"{model_name}_probe.npy", probe_preds.astype(np.float32))
    summary = {
        "model_name": model_name,
        "num_params": count_parameters(model),
        "best_epoch": best_epoch,
        "epochs_ran": len(history),
        "train_time_sec": total_sec,
        "avg_epoch_sec": total_sec / max(len(history), 1),
        "inference_ratings_per_sec": float((len(bundle.val) + len(bundle.probe)) / max(inf_sec, 1e-6)),
        "peak_vram_mb": get_peak_vram_mb(),
        "val_metrics": val_metrics,
        "probe_metrics": probe_metrics,
        "history": history,
    }
    if extra:
        summary.update(extra)
    with open(metric_dir / f"{model_name}_result.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(
        f"  -> [{model_name}] BEST (ep {best_epoch}): "
        f"Val RMSE={val_metrics['rmse']:.4f} | Probe RMSE={probe_metrics['rmse']:.4f} | "
        f"Probe MAE={probe_metrics['mae']:.4f} | Time={total_sec:.1f}s",
        flush=True,
    )
    return summary


class _EarlyStopper:
    def __init__(self, patience: int, ckpt_path: Path) -> None:
        self.patience = patience
        self.ckpt_path = ckpt_path
        self.best = float("inf")
        self.best_epoch = 0
        self.bad = 0

    def step(self, model: nn.Module, epoch: int, val_rmse: float) -> bool:
        """Save checkpoint on improvement; return True when training should stop."""
        if val_rmse < self.best - 1e-5:
            self.best, self.best_epoch, self.bad = val_rmse, epoch, 0
            torch.save(model.state_dict(), self.ckpt_path)
            return False
        self.bad += 1
        if self.bad >= self.patience:
            print(f"  Early stopping triggered at epoch {epoch} (best={self.best_epoch}).", flush=True)
            return True
        return False


def _make_scheduler(optimizer: torch.optim.Optimizer, lr: float, schedule_epochs: int):
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(schedule_epochs, 1), eta_min=lr * 0.05
    )


def _refit_result(
    model_name: str,
    bundle: NetflixDatasetBundle,
    probe_preds: np.ndarray,
    epochs: int,
    total_sec: float,
    clip_min: float,
    clip_max: float,
) -> Dict[str, Any]:
    metrics = compute_regression_metrics(bundle.probe.rating, probe_preds, clip_min, clip_max)
    print(
        f"  -> [{model_name} | refit train+val, {epochs} ep] Probe RMSE={metrics['rmse']:.4f} | "
        f"Probe MAE={metrics['mae']:.4f} | Time={total_sec:.1f}s",
        flush=True,
    )
    return {"probe_preds": probe_preds, "probe_metrics": metrics, "train_time_sec": total_sec}


@torch.no_grad()
def predict_pointwise(
    model: nn.Module,
    batcher: TensorRatingBatcher,
    use_amp: bool = False,
) -> np.ndarray:
    """Run batched inference for any pointwise model(user, movie, day) -> rating."""
    model.eval()
    preds = np.empty(batcher.n, dtype=np.float32)
    amp_enabled = use_amp and batcher.device.type == "cuda"
    pos = 0
    for u, m, _, d in batcher:
        with torch.amp.autocast(device_type=batcher.device.type, enabled=amp_enabled):
            out = model(u, m, d)
        bsz = out.shape[0]
        preds[pos : pos + bsz] = out.float().cpu().numpy()
        pos += bsz
    return preds


def train_pointwise_model(
    model_name: str,
    model: nn.Module,
    bundle: NetflixDatasetBundle,
    model_cfg: Dict[str, Any],
    train_cfg: Dict[str, Any],
    device: torch.device,
    output_dir: Path,
    epochs_override: Optional[int] = None,
    probe_context: Optional[NetflixDatasetBundle] = None,
    refit: bool = False,
    schedule_epochs: Optional[int] = None,
) -> Dict[str, Any]:
    """Train pointwise models (BiasBaseline, BiasedMF, TimeMF, SVD++, TimeSVD++).

    refit=True: train exactly `epochs_override` epochs on `bundle` (= train ∪ val) with no
    val-based early stopping, and only score probe.
    probe_context: bundle whose train split (train ∪ val) supplies N(u) for the probe pass.
    """
    epochs = int(epochs_override or model_cfg["epochs"])
    sched_epochs = int(schedule_epochs or epochs)
    batch_size = int(model_cfg["batch_size"])
    lr = float(model_cfg["lr"])
    wd = float(model_cfg.get("weight_decay", 0.0))
    bias_wd = float(model_cfg.get("bias_weight_decay", wd))
    reg = float(model_cfg.get("reg", 0.0))
    bias_reg = float(model_cfg.get("bias_reg", 0.0))
    use_reg = reg > 0.0 or bias_reg > 0.0
    patience = int(train_cfg.get("early_stopping_patience", 4))
    clip_min = float(train_cfg.get("clip_min", 1.0))
    clip_max = float(train_cfg.get("clip_max", 5.0))
    use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"

    model = model.to(device)
    reset_peak_vram()

    train_batcher = TensorRatingBatcher(bundle.train, batch_size=batch_size, device=device, shuffle=True)
    eval_bsz = max(batch_size, 131072)
    val_batcher = None if refit else TensorRatingBatcher(bundle.val, batch_size=eval_bsz, device=device, shuffle=False)

    # Separate weight decay for biases vs latent factors (AdamW decoupled decay; with
    # per-sample `reg` / `bias_reg` set, keep these at 0 in the config)
    bias_params, factor_params = [], []
    for pname, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "bias" in pname or "alpha" in pname or pname == "global_bias":
            bias_params.append(param)
        else:
            factor_params.append(param)

    param_groups = []
    if bias_params:
        param_groups.append({"params": bias_params, "weight_decay": bias_wd})
    if factor_params:
        param_groups.append({"params": factor_params, "weight_decay": wd})

    optimizer = torch.optim.AdamW(param_groups, lr=lr)
    scheduler = _make_scheduler(optimizer, lr, sched_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir, _, _ = _prepare_dirs(output_dir)
    stopper = _EarlyStopper(patience, ckpt_dir / f"{model_name}_best.pt")

    history: List[Dict[str, Any]] = []
    t_total = time.time()

    print(
        f"\n=== {'Refit' if refit else 'Training'} [{model_name}] | params={count_parameters(model):,} | "
        f"device={device} | epochs={epochs} | batch_size={batch_size:,} | reg={reg} / bias_reg={bias_reg} ===",
        flush=True,
    )

    for epoch in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        # Accumulate on-device: calling .item() every step forces a GPU sync per batch
        running_sq_err = torch.zeros((), device=device, dtype=torch.float64)
        running_cnt = 0

        for u, m, r, d in train_batcher:
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                if use_reg:
                    pred, factor_sq, bias_sq = model(u, m, d, return_reg=True)
                    mse = torch.mean((pred.float() - r) ** 2)
                    loss = mse + reg * factor_sq + bias_reg * bias_sq
                else:
                    pred = model(u, m, d)
                    mse = torch.mean((pred.float() - r) ** 2)
                    loss = mse
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bsz = r.shape[0]
            running_sq_err += mse.detach().double() * bsz
            running_cnt += bsz

        scheduler.step()
        train_rmse = float(np.sqrt(running_sq_err.item() / max(running_cnt, 1)))

        row = {"epoch": epoch, "train_rmse": train_rmse, "lr": float(scheduler.get_last_lr()[0])}
        if refit:
            row["epoch_sec"] = time.time() - t_ep
            history.append(row)
            print(f"  Epoch {epoch:02d}/{epochs:02d} | train_rmse={train_rmse:.4f} | {row['epoch_sec']:.1f}s", flush=True)
            continue

        val_preds = predict_pointwise(model, val_batcher, use_amp=use_amp)
        val_m = compute_regression_metrics(bundle.val.rating, val_preds, clip_min, clip_max)
        row.update({"val_rmse": val_m["rmse"], "val_mae": val_m["mae"], "epoch_sec": time.time() - t_ep})
        history.append(row)
        print(
            f"  Epoch {epoch:02d}/{epochs:02d} | train_rmse={train_rmse:.4f} | "
            f"val_rmse={val_m['rmse']:.4f} | val_mae={val_m['mae']:.4f} | {row['epoch_sec']:.1f}s",
            flush=True,
        )
        if stopper.step(model, epoch, val_m["rmse"]):
            break

    total_sec = time.time() - t_total
    del train_batcher
    probe_batcher = TensorRatingBatcher(bundle.probe, batch_size=eval_bsz, device=device, shuffle=False)

    if refit:
        probe_preds = predict_pointwise(model, probe_batcher, use_amp=use_amp)
        return _refit_result(model_name, bundle, probe_preds, epochs, total_sec, clip_min, clip_max)

    model.load_state_dict(torch.load(stopper.ckpt_path, map_location=device, weights_only=True))

    t_inf = time.time()
    best_val_preds = predict_pointwise(model, val_batcher, use_amp=use_amp)
    inf_sec = time.time() - t_inf

    extra: Dict[str, Any] = {}
    if probe_context is not None and getattr(model, "use_implicit", False):
        # N(u) for probe = train ∪ val movies (all known to precede probe in time)
        max_hist = int(model_cfg.get("max_implicit_hist", 128))
        hist_m, hist_l = probe_context.build_capped_implicit_history(max_hist=max_hist)
        model.set_implicit_history(hist_m, hist_l)
        extra["probe_context"] = "train+val"

    t_inf = time.time()
    best_probe_preds = predict_pointwise(model, probe_batcher, use_amp=use_amp)
    inf_sec += time.time() - t_inf

    return _finalize_run(
        model_name, model, bundle, output_dir, best_val_preds, best_probe_preds, history,
        stopper.best_epoch, total_sec, inf_sec, clip_min, clip_max, extra,
    )


@torch.no_grad()
def predict_autorec_split(
    model: nn.Module,
    context_batcher: UserCSRBatcher,
    split: SplitArrays,
    num_users: int,
    global_mean: float,
    use_amp: bool = False,
    user_batch_size: int = 512,
) -> np.ndarray:
    """Score one split; each user's input vector comes from `context_batcher`'s CSR.

    Pass a train-only batcher for val, and (optionally) a train ∪ val batcher for probe.
    """
    model.eval()
    dev = context_batcher.device
    amp_enabled = use_amp and dev.type == "cuda"
    sp_indptr = _split_indptr(split, num_users)
    eval_users = np.nonzero(np.diff(sp_indptr) > 0)[0].astype(np.int64)
    preds = np.full(len(split), global_mean, dtype=np.float32)
    sp_movie = torch.from_numpy(split.movie).to(dev)

    for start in range(0, len(eval_users), user_batch_size):
        batch_u = eval_users[start : start + user_batch_size]
        x, _ = context_batcher.build_dense_batch(batch_u)
        with torch.amp.autocast(device_type=dev.type, enabled=amp_enabled):
            recon = model(x)
        # The split is user-sorted, so this batch's targets form one contiguous range
        lo, hi = int(sp_indptr[batch_u[0]]), int(sp_indptr[batch_u[-1] + 1])
        counts = torch.from_numpy(np.diff(sp_indptr[batch_u[0] : batch_u[-1] + 2])).to(dev)
        rows_all = torch.repeat_interleave(
            torch.arange(int(batch_u[-1] - batch_u[0] + 1), device=dev), counts
        )
        row_of_user = torch.full((int(batch_u[-1] - batch_u[0] + 1),), -1, dtype=torch.long, device=dev)
        row_of_user[torch.from_numpy(batch_u - batch_u[0]).to(dev)] = torch.arange(len(batch_u), device=dev)
        rows = row_of_user[rows_all]
        preds[lo:hi] = recon[rows, sp_movie[lo:hi].long()].float().cpu().numpy()
    return preds


def train_autorec_model(
    model_name: str,
    model: nn.Module,
    bundle: NetflixDatasetBundle,
    model_cfg: Dict[str, Any],
    train_cfg: Dict[str, Any],
    device: torch.device,
    output_dir: Path,
    epochs_override: Optional[int] = None,
    probe_context: Optional[NetflixDatasetBundle] = None,
    refit: bool = False,
    schedule_epochs: Optional[int] = None,
) -> Dict[str, Any]:
    """Train DeepAutoRec with Masked MSE Loss and Dense Re-feeding (Kuchaiev & Ginsburg, 2017)."""
    epochs = int(epochs_override or model_cfg["epochs"])
    sched_epochs = int(schedule_epochs or epochs)
    batch_size = int(model_cfg["batch_size"])
    lr = float(model_cfg["lr"])
    wd = float(model_cfg.get("weight_decay", 5e-4))
    refeed_steps = int(model_cfg.get("dense_refeed_steps", 1))
    patience = int(train_cfg.get("early_stopping_patience", 5))
    clip_min = float(train_cfg.get("clip_min", 1.0))
    clip_max = float(train_cfg.get("clip_max", 5.0))
    use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"

    model = model.to(device)
    reset_peak_vram()

    batcher = UserCSRBatcher(bundle, batch_size=batch_size, shuffle=True, seed=42, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = _make_scheduler(optimizer, lr, sched_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir, _, _ = _prepare_dirs(output_dir)
    stopper = _EarlyStopper(patience, ckpt_dir / f"{model_name}_best.pt")
    history: List[Dict[str, Any]] = []
    t_total = time.time()

    print(
        f"\n=== {'Refit' if refit else 'Training'} [{model_name}] | params={count_parameters(model):,} | "
        f"device={device} | epochs={epochs} | user_batch={batch_size} ===",
        flush=True,
    )

    def score(split: SplitArrays, ctx: UserCSRBatcher) -> np.ndarray:
        return predict_autorec_split(
            model, ctx, split, bundle.num_users, bundle.global_mean, use_amp=use_amp,
            user_batch_size=max(batch_size, 512),
        )

    for epoch in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        running_sq_err = torch.zeros((), device=device, dtype=torch.float64)
        running_cnt = torch.zeros((), device=device, dtype=torch.float64)

        for _, x, mask in batcher.iter_batches():
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                out = model(x)
                diff = (out.float() - x) * mask
                denom = mask.sum().clamp(min=1.0)
                loss = (diff * diff).sum() / denom
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_sq_err += (diff.detach() ** 2).sum().double()
            running_cnt += denom.detach().double()

            # Dense re-feeding step (Kuchaiev & Ginsburg 2017): self-consistency over full dense output
            for _ in range(refeed_steps):
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    x_refeed = out.detach().float().clamp(clip_min, clip_max)
                    out2 = model(x_refeed)
                    loss2 = torch.mean((out2.float() - x_refeed) ** 2)
                scaler.scale(loss2).backward()
                scaler.step(optimizer)
                scaler.update()
                out = out2

        scheduler.step()
        train_rmse = float(np.sqrt(running_sq_err.item() / max(running_cnt.item(), 1.0)))
        row = {"epoch": epoch, "train_rmse": train_rmse, "lr": float(scheduler.get_last_lr()[0])}
        if refit:
            row["epoch_sec"] = time.time() - t_ep
            history.append(row)
            print(f"  Epoch {epoch:02d}/{epochs:02d} | train_rmse={train_rmse:.4f} | {row['epoch_sec']:.1f}s", flush=True)
            continue

        val_preds = score(bundle.val, batcher)
        val_m = compute_regression_metrics(bundle.val.rating, val_preds, clip_min, clip_max)
        row.update({"val_rmse": val_m["rmse"], "val_mae": val_m["mae"], "epoch_sec": time.time() - t_ep})
        history.append(row)
        print(
            f"  Epoch {epoch:02d}/{epochs:02d} | train_rmse={train_rmse:.4f} | "
            f"val_rmse={val_m['rmse']:.4f} | val_mae={val_m['mae']:.4f} | {row['epoch_sec']:.1f}s",
            flush=True,
        )
        if stopper.step(model, epoch, val_m["rmse"]):
            break

    total_sec = time.time() - t_total
    if refit:
        probe_preds = score(bundle.probe, batcher)
        return _refit_result(model_name, bundle, probe_preds, epochs, total_sec, clip_min, clip_max)

    model.load_state_dict(torch.load(stopper.ckpt_path, map_location=device, weights_only=True))

    t_inf = time.time()
    best_val_preds = score(bundle.val, batcher)  # val ALWAYS scored from train-only input
    extra: Dict[str, Any] = {}
    probe_batcher = batcher
    if probe_context is not None:
        del batcher
        probe_batcher = UserCSRBatcher(probe_context, batch_size=batch_size, shuffle=False, device=device)
        extra["probe_context"] = "train+val"
    best_probe_preds = score(bundle.probe, probe_batcher)
    inf_sec = time.time() - t_inf

    return _finalize_run(
        model_name, model, bundle, output_dir, best_val_preds, best_probe_preds, history,
        stopper.best_epoch, total_sec, inf_sec, clip_min, clip_max, extra,
    )


@torch.no_grad()
def predict_sequential_split(
    model: nn.Module,
    bundle: NetflixDatasetBundle,
    split: SplitArrays,
    max_seq_len: int,
    device: torch.device,
    use_amp: bool = False,
    user_batch_size: int = 512,
    context: Optional[NetflixDatasetBundle] = None,
) -> np.ndarray:
    """Strictly causal inference on val or probe split for CausalRatingTransformer.

    History is read from `context.train` (default: `bundle.train`). For probe, a train ∪ val
    context is causal because every val rating precedes the same user's probe ratings.

    For every target (u, m_target, d_target), only uses user u's training history with
    `train_day <= d_target` (never sees future ratings). Fast path encodes each user's
    final training state once whenever all targets satisfy `d_target >= last_train_day`.
    """
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"

    ctx = context if context is not None else bundle
    preds = np.full(len(split), bundle.global_mean, dtype=np.float32)
    indptr = ctx.user_indptr
    tr_movie = ctx.train.movie
    tr_rating = ctx.train.rating
    tr_day = ctx.train.day
    pad_movie = bundle.num_movies

    # Group split indices by user (val and probe are already sorted by user_idx)
    sp_indptr = _split_indptr(split, bundle.num_users)
    eval_users = np.nonzero(np.diff(sp_indptr) > 0)[0].astype(np.int32)

    # Identify users whose targets all occur >= their last train day (fast batch path)
    fast_users: List[int] = []
    slow_items: List[Tuple[int, int]] = []  # (split_row_idx, user_idx)

    for u in eval_users:
        s_tr, e_tr = int(indptr[u]), int(indptr[u + 1])
        s_sp, e_sp = int(sp_indptr[u]), int(sp_indptr[u + 1])
        if e_tr == s_tr:
            # Cold user with zero train history: score with zero context + residual biases
            for idx in range(s_sp, e_sp):
                slow_items.append((idx, int(u)))
            continue
        last_tr_d = int(tr_day[e_tr - 1])
        min_sp_d = int(split.day[s_sp:e_sp].min())
        if min_sp_d >= last_tr_d:
            fast_users.append(int(u))
        else:
            for idx in range(s_sp, e_sp):
                slow_items.append((idx, int(u)))

    # 1. Fast path: encode each user's last <= max_seq_len train history once
    fast_arr = np.asarray(fast_users, dtype=np.int32)
    for start in range(0, len(fast_arr), user_batch_size):
        batch_u = fast_arr[start : start + user_batch_size]
        bsz = len(batch_u)
        lens = np.minimum(indptr[batch_u + 1] - indptr[batch_u], max_seq_len)
        b_max = int(lens.max())

        h_m = np.full((bsz, b_max), pad_movie, dtype=np.int64)
        h_r = np.zeros((bsz, b_max), dtype=np.int64)
        last_pos = np.zeros(bsz, dtype=np.int64)
        last_days = np.zeros(bsz, dtype=np.int32)

        for row, u in enumerate(batch_u):
            e_tr = int(indptr[u + 1])
            l = int(lens[row])
            s_win = e_tr - l
            h_m[row, :l] = tr_movie[s_win:e_tr]
            h_r[row, :l] = tr_rating[s_win:e_tr]
            last_pos[row] = l - 1
            last_days[row] = int(tr_day[e_tr - 1])

        h_m_t = torch.from_numpy(h_m).to(device, non_blocking=True)
        h_r_t = torch.from_numpy(h_r).to(device, non_blocking=True)
        last_pos_t = torch.from_numpy(last_pos).to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            seq_out = model.encode_history(h_m_t, h_r_t)  # (B, L, D)
            user_states = seq_out[torch.arange(bsz, device=device), last_pos_t]  # (B, D)

            # Gather all target items belonging to this batch of users
            t_rows, t_users, t_movies, t_deltas, sp_positions = [], [], [], [], []
            for row, u in enumerate(batch_u):
                s_sp, e_sp = int(sp_indptr[u]), int(sp_indptr[u + 1])
                cnt = e_sp - s_sp
                t_rows.append(np.full(cnt, row, dtype=np.int64))
                t_users.append(np.full(cnt, u, dtype=np.int64))
                t_movies.append(split.movie[s_sp:e_sp].astype(np.int64))
                dd = np.maximum(0, split.day[s_sp:e_sp].astype(np.int32) - last_days[row])
                t_deltas.append(dd.astype(np.int64))
                sp_positions.append(np.arange(s_sp, e_sp, dtype=np.int64))

            row_idx_t = torch.from_numpy(np.concatenate(t_rows)).to(device, non_blocking=True)
            u_t = torch.from_numpy(np.concatenate(t_users)).to(device, non_blocking=True)
            m_t = torch.from_numpy(np.concatenate(t_movies)).to(device, non_blocking=True)
            dd_t = torch.from_numpy(np.concatenate(t_deltas)).to(device, non_blocking=True)
            out_preds = model.score_from_state(user_states[row_idx_t], u_t, m_t, dd_t)

        preds[np.concatenate(sp_positions)] = out_preds.float().cpu().numpy()

    # 2. Slow path (strictly causal prefix truncation for targets earlier than last_train_day,
    #    or cold users with 0 train history)
    if slow_items:
        for start in range(0, len(slow_items), user_batch_size):
            chunk = slow_items[start : start + user_batch_size]
            bsz = len(chunk)
            spans = []
            max_l = 1
            for sp_idx, u in chunk:
                s_tr, e_tr = int(indptr[u]), int(indptr[u + 1])
                target_d = int(split.day[sp_idx])
                if e_tr > s_tr:
                    # Keep strictly train entries with day <= target_d
                    rel_end = int(np.searchsorted(tr_day[s_tr:e_tr], target_d, side="right"))
                    hist_end = s_tr + rel_end
                    l = min(hist_end - s_tr, max_seq_len)
                else:
                    hist_end = s_tr
                    l = 0
                spans.append((sp_idx, u, hist_end, l))
                if l > max_l:
                    max_l = l

            h_m = np.full((bsz, max_l), pad_movie, dtype=np.int64)
            h_r = np.zeros((bsz, max_l), dtype=np.int64)
            last_pos = np.zeros(bsz, dtype=np.int64)
            has_hist = np.zeros(bsz, dtype=np.bool_)
            u_arr = np.zeros(bsz, dtype=np.int64)
            m_arr = np.zeros(bsz, dtype=np.int64)
            dd_arr = np.zeros(bsz, dtype=np.int64)
            sp_arr = np.zeros(bsz, dtype=np.int64)

            for row, (sp_idx, u, hist_end, l) in enumerate(spans):
                u_arr[row] = u
                m_arr[row] = int(split.movie[sp_idx])
                sp_arr[row] = sp_idx
                if l > 0:
                    s_win = hist_end - l
                    h_m[row, :l] = tr_movie[s_win:hist_end]
                    h_r[row, :l] = tr_rating[s_win:hist_end]
                    last_pos[row] = l - 1
                    has_hist[row] = True
                    dd_arr[row] = max(0, int(split.day[sp_idx]) - int(tr_day[hist_end - 1]))

            h_m_t = torch.from_numpy(h_m).to(device, non_blocking=True)
            h_r_t = torch.from_numpy(h_r).to(device, non_blocking=True)
            last_pos_t = torch.from_numpy(last_pos).to(device, non_blocking=True)
            has_hist_t = torch.from_numpy(has_hist).to(device, non_blocking=True)
            u_t = torch.from_numpy(u_arr).to(device, non_blocking=True)
            m_t = torch.from_numpy(m_arr).to(device, non_blocking=True)
            dd_t = torch.from_numpy(dd_arr).to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                seq_out = model.encode_history(h_m_t, h_r_t)
                states = seq_out[torch.arange(bsz, device=device), last_pos_t]
                states = states * has_hist_t.unsqueeze(-1).to(states.dtype)
                out_preds = model.score_from_state(states, u_t, m_t, dd_t)

            preds[sp_arr] = out_preds.float().cpu().numpy()

    return preds


def train_sequential_model(
    model_name: str,
    model: nn.Module,
    bundle: NetflixDatasetBundle,
    model_cfg: Dict[str, Any],
    train_cfg: Dict[str, Any],
    device: torch.device,
    output_dir: Path,
    epochs_override: Optional[int] = None,
    probe_context: Optional[NetflixDatasetBundle] = None,
    refit: bool = False,
    schedule_epochs: Optional[int] = None,
) -> Dict[str, Any]:
    """Train CausalRatingTransformer with parallel sequence prediction and causal evaluation."""
    epochs = int(epochs_override or model_cfg["epochs"])
    sched_epochs = int(schedule_epochs or epochs)
    batch_size = int(model_cfg["batch_size"])
    max_seq_len = int(model_cfg["max_seq_len"])
    lr = float(model_cfg["lr"])
    wd = float(model_cfg.get("weight_decay", 1e-3))
    patience = int(train_cfg.get("early_stopping_patience", 4))
    clip_min = float(train_cfg.get("clip_min", 1.0))
    clip_max = float(train_cfg.get("clip_max", 5.0))
    use_amp = bool(train_cfg.get("use_amp", True)) and device.type == "cuda"

    model = model.to(device)
    reset_peak_vram()

    batcher = CausalSequenceBatcher(
        bundle,
        max_seq_len=max_seq_len,
        batch_size=batch_size,
        shuffle=True,
        random_window=True,
        seed=42,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = _make_scheduler(optimizer, lr, sched_epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir, _, _ = _prepare_dirs(output_dir)
    stopper = _EarlyStopper(patience, ckpt_dir / f"{model_name}_best.pt")
    history: List[Dict[str, Any]] = []
    t_total = time.time()

    print(
        f"\n=== {'Refit' if refit else 'Training'} [{model_name}] | params={count_parameters(model):,} | "
        f"device={device} | epochs={epochs} | seq_batch={batch_size} | max_len={max_seq_len} ===",
        flush=True,
    )

    def score(split: SplitArrays, ctx: Optional[NetflixDatasetBundle] = None) -> np.ndarray:
        return predict_sequential_split(
            model, bundle, split, max_seq_len=max_seq_len, device=device, use_amp=use_amp, context=ctx
        )

    for epoch in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        running_sq_err = torch.zeros((), device=device, dtype=torch.float64)
        running_cnt = torch.zeros((), device=device, dtype=torch.float64)

        for batch in batcher.iter_batches(device):
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                preds = model(
                    batch["user"],
                    batch["hist_movie"],
                    batch["hist_rating"],
                    batch["target_movie"],
                    batch["delta_days"],
                )
                mask = batch["valid_mask"].float()
                diff = (preds.float() - batch["target_rating"]) * mask
                denom = mask.sum().clamp(min=1.0)
                loss = (diff * diff).sum() / denom

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

            running_sq_err += (diff.detach() ** 2).sum().double()
            running_cnt += denom.detach().double()

        scheduler.step()
        train_rmse = float(np.sqrt(running_sq_err.item() / max(running_cnt.item(), 1.0)))
        row = {"epoch": epoch, "train_rmse": train_rmse, "lr": float(scheduler.get_last_lr()[0])}
        if refit:
            row["epoch_sec"] = time.time() - t_ep
            history.append(row)
            print(f"  Epoch {epoch:02d}/{epochs:02d} | train_rmse={train_rmse:.4f} | {row['epoch_sec']:.1f}s", flush=True)
            continue

        val_preds = score(bundle.val)
        val_m = compute_regression_metrics(bundle.val.rating, val_preds, clip_min, clip_max)
        row.update({"val_rmse": val_m["rmse"], "val_mae": val_m["mae"], "epoch_sec": time.time() - t_ep})
        history.append(row)
        print(
            f"  Epoch {epoch:02d}/{epochs:02d} | train_rmse={train_rmse:.4f} | "
            f"val_rmse={val_m['rmse']:.4f} | val_mae={val_m['mae']:.4f} | {row['epoch_sec']:.1f}s",
            flush=True,
        )
        if stopper.step(model, epoch, val_m["rmse"]):
            break

    total_sec = time.time() - t_total
    if refit:
        probe_preds = score(bundle.probe)
        return _refit_result(model_name, bundle, probe_preds, epochs, total_sec, clip_min, clip_max)

    model.load_state_dict(torch.load(stopper.ckpt_path, map_location=device, weights_only=True))

    t_inf = time.time()
    best_val_preds = score(bundle.val)  # val ALWAYS uses train-only history
    best_probe_preds = score(bundle.probe, probe_context)
    inf_sec = time.time() - t_inf

    extra = {"probe_context": "train+val"} if probe_context is not None else None
    return _finalize_run(
        model_name, model, bundle, output_dir, best_val_preds, best_probe_preds, history,
        stopper.best_epoch, total_sec, inf_sec, clip_min, clip_max, extra,
    )
