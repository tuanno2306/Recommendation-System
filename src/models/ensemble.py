"""Stage 6: Multi-family Meta-Ensembling / Blending (Ridge, NNLS, and GBDT/MLP Meta-Blender).

All ensemble parameters and hyperparameters are fit STRICTLY on `val` predictions and
evaluated blindly on the untouched `probe` test set.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import nnls

from src.data.loaders import NetflixDatasetBundle, SplitArrays
from src.training.metrics import compute_regression_metrics


def _build_design_matrix(
    model_names: List[str],
    pred_dir: Path,
    split_name: str,
    clip_min: float = 1.0,
    clip_max: float = 5.0,
) -> np.ndarray:
    cols = []
    for name in model_names:
        p = np.load(pred_dir / f"{name}_{split_name}.npy").astype(np.float64)
        cols.append(np.clip(p, clip_min, clip_max))
    return np.column_stack(cols)


def _build_meta_features(
    X_preds: np.ndarray,
    bundle: NetflixDatasetBundle,
    split: SplitArrays,
) -> np.ndarray:
    """Combine base model predictions with lightweight user/movie/disagreement meta-features."""
    pred_mean = X_preds.mean(axis=1, keepdims=True)
    pred_std = X_preds.std(axis=1, keepdims=True)
    pred_min = X_preds.min(axis=1, keepdims=True)
    pred_max = X_preds.max(axis=1, keepdims=True)
    u_log_cnt = np.log1p(bundle.user_train_counts[split.user].astype(np.float64))[:, None]
    m_log_cnt = np.log1p(bundle.movie_train_counts[split.movie].astype(np.float64))[:, None]
    day_norm = (split.day.astype(np.float64) / max(bundle.num_days, 1))[:, None]
    return np.hstack([X_preds, pred_mean, pred_std, pred_min, pred_max, u_log_cnt, m_log_cnt, day_norm])


def _fit_ridge_cv(
    X: np.ndarray,
    y: np.ndarray,
    alphas: List[float],
    n_folds: int = 5,
    seed: int = 42,
) -> Tuple[np.ndarray, float, float, float]:
    """Closed-form Ridge Regression with K-fold CV on val (no sklearn required).

    Returns (weights, intercept, best_alpha, out-of-fold CV RMSE). The OOF RMSE is the honest
    val number: the in-sample val RMSE of a blender fit on val is optimistically biased.
    """
    n, d = X.shape
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    folds = np.array_split(perm, n_folds)

    def solve_ridge(X_tr: np.ndarray, y_tr: np.ndarray, alpha: float) -> Tuple[np.ndarray, float]:
        x_mean = X_tr.mean(axis=0)
        y_mean = y_tr.mean()
        Xc = X_tr - x_mean
        yc = y_tr - y_mean
        A = Xc.T @ Xc + alpha * np.eye(d, dtype=np.float64)
        b = Xc.T @ yc
        w = np.linalg.solve(A, b)
        intercept = float(y_mean - x_mean @ w)
        return w, intercept

    best_alpha = alphas[0]
    best_cv_rmse = float("inf")
    for alpha in alphas:
        sq_err = 0.0
        for k in range(n_folds):
            va_idx = folds[k]
            tr_idx = np.concatenate([folds[j] for j in range(n_folds) if j != k])
            w, b = solve_ridge(X[tr_idx], y[tr_idx], alpha)
            pred = np.clip(X[va_idx] @ w + b, 1.0, 5.0)
            diff = pred - y[va_idx]
            sq_err += float(np.sum(diff * diff))
        cv_rmse = float(np.sqrt(sq_err / n))
        if cv_rmse < best_cv_rmse:
            best_cv_rmse = cv_rmse
            best_alpha = alpha

    w_final, b_final = solve_ridge(X, y, best_alpha)
    return w_final, b_final, best_alpha, best_cv_rmse


def _fit_nnls_with_intercept(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, float]:
    """Non-negative Least Squares weights with centered intercept."""
    x_mean = X.mean(axis=0)
    y_mean = float(y.mean())
    w, _ = nnls(X - x_mean, y - y_mean)
    intercept = float(y_mean - x_mean @ w)
    return w, intercept


def _fit_nonlinear_blender(
    X_val_meta: np.ndarray,
    y_val: np.ndarray,
    X_probe_meta: np.ndarray,
    ens_cfg: Dict[str, Any],
    seed: int = 42,
    val_users: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Fit LightGBM (preferred on Kaggle), fallback to sklearn HGB or PyTorch Meta-MLP."""
    n = len(y_val)
    rng = np.random.default_rng(seed)
    frac = float(ens_cfg.get("gbdt_val_split", 0.2))
    if val_users is not None:
        # Hold out whole users so early stopping is not fooled by same-user rows on both sides
        uniq = np.unique(val_users)
        held = rng.choice(uniq, size=max(1, int(len(uniq) * frac)), replace=False)
        is_held = np.isin(val_users, held)
        va_idx = np.nonzero(is_held)[0]
        tr_idx = np.nonzero(~is_held)[0]
    else:
        perm = rng.permutation(n)
        holdout_n = max(1, int(n * frac))
        va_idx = perm[:holdout_n]
        tr_idx = perm[holdout_n:]

    # 1. LightGBM (pre-installed on Kaggle)
    try:
        import lightgbm as lgb

        model = lgb.LGBMRegressor(
            n_estimators=int(ens_cfg.get("gbdt_n_estimators", 300)),
            learning_rate=float(ens_cfg.get("gbdt_learning_rate", 0.05)),
            max_depth=int(ens_cfg.get("gbdt_max_depth", 5)),
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(
            X_val_meta[tr_idx],
            y_val[tr_idx],
            eval_set=[(X_val_meta[va_idx], y_val[va_idx])],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        val_pred = model.predict(X_val_meta).astype(np.float32)
        probe_pred = model.predict(X_probe_meta).astype(np.float32)
        return val_pred, probe_pred, "LightGBM"
    except ImportError:
        pass

    # 2. scikit-learn HistGradientBoostingRegressor
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor

        model = HistGradientBoostingRegressor(
            max_iter=int(ens_cfg.get("gbdt_n_estimators", 250)),
            learning_rate=float(ens_cfg.get("gbdt_learning_rate", 0.05)),
            max_depth=int(ens_cfg.get("gbdt_max_depth", 5)),
            l2_regularization=5.0,
            early_stopping=True,
            random_state=seed,
        )
        model.fit(X_val_meta[tr_idx], y_val[tr_idx])
        val_pred = model.predict(X_val_meta).astype(np.float32)
        probe_pred = model.predict(X_probe_meta).astype(np.float32)
        return val_pred, probe_pred, "HistGradientBoosting"
    except ImportError:
        pass

    # 3. PyTorch Residual Meta-MLP fallback (works everywhere with zero extra deps)
    import torch
    import torch.nn as nn

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mu = X_val_meta[tr_idx].mean(axis=0, keepdims=True)
    sd = X_val_meta[tr_idx].std(axis=0, keepdims=True) + 1e-6

    Xtr = torch.from_numpy(((X_val_meta[tr_idx] - mu) / sd).astype(np.float32)).to(device)
    ytr = torch.from_numpy(y_val[tr_idx].astype(np.float32)).to(device)
    Xva = torch.from_numpy(((X_val_meta[va_idx] - mu) / sd).astype(np.float32)).to(device)
    yva = torch.from_numpy(y_val[va_idx].astype(np.float32)).to(device)

    in_dim = X_val_meta.shape[1]
    base_mean_tr = torch.from_numpy(X_val_meta[tr_idx, :1].mean(axis=1).astype(np.float32)).to(device)
    net = nn.Sequential(
        nn.Linear(in_dim, 32),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(32, 16),
        nn.GELU(),
        nn.Linear(16, 1),
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)

    best_loss = float("inf")
    best_state = None
    bsz = 4096
    for _ in range(15):
        net.train()
        p_idx = torch.randperm(len(Xtr), device=device)
        for s in range(0, len(Xtr), bsz):
            idx = p_idx[s : s + bsz]
            opt.zero_grad(set_to_none=True)
            out = net(Xtr[idx]).squeeze(-1) + base_mean_tr[idx]
            loss = torch.mean((out - ytr[idx]) ** 2)
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            va_base = torch.from_numpy(X_val_meta[va_idx, :1].mean(axis=1).astype(np.float32)).to(device)
            va_out = net(Xva).squeeze(-1) + va_base
            va_loss = float(torch.mean((va_out - yva) ** 2).item())
            if va_loss < best_loss:
                best_loss = va_loss
                best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}

    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        Xv_all = torch.from_numpy(((X_val_meta - mu) / sd).astype(np.float32)).to(device)
        Xp_all = torch.from_numpy(((X_probe_meta - mu) / sd).astype(np.float32)).to(device)
        val_pred = (net(Xv_all).squeeze(-1).cpu().numpy() + X_val_meta[:, 0]).astype(np.float32)
        probe_pred = (net(Xp_all).squeeze(-1).cpu().numpy() + X_probe_meta[:, 0]).astype(np.float32)
    return val_pred, probe_pred, "MetaMLP-Fallback"


def run_ensemble_blending(
    model_names: List[str],
    bundle: NetflixDatasetBundle,
    cfg: Dict[str, Any],
    output_dir: Path,
) -> Dict[str, Any]:
    """Fit Ridge, NNLS, and Non-linear Meta-Blender on val predictions and score on probe."""
    t0 = time.time()
    pred_dir = output_dir / "predictions"
    metric_dir = output_dir / "metrics"
    metric_dir.mkdir(parents=True, exist_ok=True)

    available = [
        m for m in model_names
        if (pred_dir / f"{m}_val.npy").exists() and (pred_dir / f"{m}_probe.npy").exists()
    ]
    if len(available) < 2:
        raise RuntimeError(f"Need at least 2 trained base models for ensembling; found: {available}")

    clip_min = float(cfg["training"].get("clip_min", 1.0))
    clip_max = float(cfg["training"].get("clip_max", 5.0))
    ens_cfg = cfg["ensemble"]
    seed = int(cfg["project"]["seed"])

    X_val = _build_design_matrix(available, pred_dir, "val", clip_min, clip_max)
    X_probe = _build_design_matrix(available, pred_dir, "probe", clip_min, clip_max)
    y_val = bundle.val.rating.astype(np.float64)
    y_probe = bundle.probe.rating.astype(np.float64)

    print(f"\n=== Stage 6: Ensembling {len(available)} models: {available} ===", flush=True)

    # 1. Ridge Regression Blending
    w_ridge, b_ridge, best_alpha, ridge_cv_rmse = _fit_ridge_cv(
        X_val, y_val, alphas=list(ens_cfg["ridge_alphas"]), seed=seed
    )
    ridge_val = (X_val @ w_ridge + b_ridge).astype(np.float32)
    ridge_probe = (X_probe @ w_ridge + b_ridge).astype(np.float32)
    np.save(pred_dir / "ensemble_ridge_val.npy", ridge_val)
    np.save(pred_dir / "ensemble_ridge_probe.npy", ridge_probe)

    ridge_res = {
        "model_name": "ensemble_ridge",
        "base_models": available,
        "best_alpha": float(best_alpha),
        "val_cv_rmse": float(ridge_cv_rmse),
        "intercept": float(b_ridge),
        "weights": {m: float(w) for m, w in zip(available, w_ridge)},
        "val_metrics": compute_regression_metrics(y_val, ridge_val, clip_min, clip_max),
        "probe_metrics": compute_regression_metrics(y_probe, ridge_probe, clip_min, clip_max),
    }
    with open(metric_dir / "ensemble_ridge_result.json", "w", encoding="utf-8") as f:
        json.dump(ridge_res, f, indent=2)

    # 2. Non-Negative Least Squares Blending
    w_nnls, b_nnls = _fit_nnls_with_intercept(X_val, y_val)
    nnls_val = (X_val @ w_nnls + b_nnls).astype(np.float32)
    nnls_probe = (X_probe @ w_nnls + b_nnls).astype(np.float32)
    np.save(pred_dir / "ensemble_nnls_val.npy", nnls_val)
    np.save(pred_dir / "ensemble_nnls_probe.npy", nnls_probe)

    nnls_res = {
        "model_name": "ensemble_nnls",
        "base_models": available,
        "intercept": float(b_nnls),
        "weights": {m: float(w) for m, w in zip(available, w_nnls)},
        "val_metrics": compute_regression_metrics(y_val, nnls_val, clip_min, clip_max),
        "probe_metrics": compute_regression_metrics(y_probe, nnls_probe, clip_min, clip_max),
    }
    with open(metric_dir / "ensemble_nnls_result.json", "w", encoding="utf-8") as f:
        json.dump(nnls_res, f, indent=2)

    # 3. Non-linear Meta-Blender (LightGBM / HGB / MetaMLP)
    X_val_meta = _build_meta_features(X_val, bundle, bundle.val)
    X_probe_meta = _build_meta_features(X_probe, bundle, bundle.probe)
    gbdt_val, gbdt_probe, backend_name = _fit_nonlinear_blender(
        X_val_meta, y_val, X_probe_meta, ens_cfg, seed=seed, val_users=bundle.val.user
    )
    np.save(pred_dir / "ensemble_gbdt_val.npy", gbdt_val)
    np.save(pred_dir / "ensemble_gbdt_probe.npy", gbdt_probe)

    gbdt_res = {
        "model_name": "ensemble_gbdt",
        "backend": backend_name,
        "base_models": available,
        "val_metrics": compute_regression_metrics(y_val, gbdt_val, clip_min, clip_max),
        "probe_metrics": compute_regression_metrics(y_probe, gbdt_probe, clip_min, clip_max),
    }
    with open(metric_dir / "ensemble_gbdt_result.json", "w", encoding="utf-8") as f:
        json.dump(gbdt_res, f, indent=2)

    print(f"  Ridge 5-fold OOF val RMSE={ridge_cv_rmse:.4f} (in-sample val RMSE below is optimistic)")
    for res in (ridge_res, nnls_res, gbdt_res):
        print(
            f"  -> [{res['model_name']}] Val RMSE={res['val_metrics']['rmse']:.4f} | "
            f"Probe RMSE={res['probe_metrics']['rmse']:.4f} | "
            f"Probe MAE={res['probe_metrics']['mae']:.4f}",
            flush=True,
        )
    print(f"  Ridge weights: { {k: round(v, 3) for k, v in ridge_res['weights'].items()} }")
    print(f"  Ensembling finished in {time.time() - t0:.1f}s.", flush=True)

    return {
        "ensemble_ridge": ridge_res,
        "ensemble_nnls": nnls_res,
        "ensemble_gbdt": gbdt_res,
    }
