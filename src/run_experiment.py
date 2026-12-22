"""Main CLI entrypoint for training individual models, ablations, ensemble, and reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import torch

from src.config import load_config, resolve_data_dir, resolve_device, resolve_output_dir
from src.data.loaders import NetflixDatasetBundle
from src.evaluation.report import generate_full_report
from src.models.bias_baseline import BiasBaseline
from src.models.biased_mf import BiasedMF
from src.models.deep_autorec import DeepAutoRec
from src.models.ensemble import run_ensemble_blending
from src.models.seq_transformer import CausalRatingTransformer
from src.models.timesvdpp import TimeSVDPlusPlus
from src.training.trainer import (
    seed_everything,
    train_autorec_model,
    train_pointwise_model,
    train_sequential_model,
)

BASE_MODELS = [
    "bias_baseline",
    "biased_mf",
    "timemf",
    "svdpp",
    "timesvdpp",
    "deep_autorec",
    "seq_transformer",
]


# Models whose probe prediction reads a per-user history (N(u), AutoRec input vector,
# or the causal sequence). For these, the probe pass can use train ∪ val as history.
HISTORY_MODELS = {"svdpp", "timesvdpp", "deep_autorec", "seq_transformer"}


def build_model(model_name: str, bundle: NetflixDatasetBundle, cfg: Dict[str, Any]) -> Tuple[torch.nn.Module, Callable]:
    """Instantiate a base model and return it with its training function."""
    m_cfg = cfg["models"][model_name]

    if model_name == "bias_baseline":
        return BiasBaseline(bundle.num_users, bundle.num_movies, bundle.global_mean), train_pointwise_model

    if model_name == "biased_mf":
        model = BiasedMF(
            bundle.num_users,
            bundle.num_movies,
            bundle.global_mean,
            embedding_dim=int(m_cfg["embedding_dim"]),
        )
        return model, train_pointwise_model

    if model_name in ("timemf", "svdpp", "timesvdpp"):
        use_time = bool(m_cfg["use_time"])
        use_implicit = bool(m_cfg["use_implicit"])
        hist_movies, hist_lens = (None, None)
        if use_implicit:
            max_hist = int(m_cfg.get("max_implicit_hist", 128))
            print(f"  Building capped implicit history table (max_hist={max_hist})...", flush=True)
            hist_movies, hist_lens = bundle.build_capped_implicit_history(max_hist=max_hist)

        model = TimeSVDPlusPlus(
            num_users=bundle.num_users,
            num_movies=bundle.num_movies,
            num_days=bundle.num_days,
            global_mean=bundle.global_mean,
            embedding_dim=int(m_cfg["embedding_dim"]),
            num_time_bins=int(m_cfg.get("num_time_bins", 30)),
            beta=float(m_cfg.get("beta", 0.4)),
            use_time=use_time,
            use_implicit=use_implicit,
            user_mean_day=bundle.user_mean_day if use_time else None,
            hist_movies=hist_movies,
            hist_lens=hist_lens,
        )
        return model, train_pointwise_model

    if model_name == "deep_autorec":
        model = DeepAutoRec(
            num_movies=bundle.num_movies,
            global_mean=bundle.global_mean,
            hidden_dims=m_cfg["hidden_dims"],
            dropout=float(m_cfg["dropout"]),
        )
        return model, train_autorec_model

    if model_name == "seq_transformer":
        model = CausalRatingTransformer(
            num_users=bundle.num_users,
            num_movies=bundle.num_movies,
            global_mean=bundle.global_mean,
            d_model=int(m_cfg["d_model"]),
            n_heads=int(m_cfg["n_heads"]),
            n_layers=int(m_cfg["n_layers"]),
            max_seq_len=int(m_cfg["max_seq_len"]),
            dropout=float(m_cfg["dropout"]),
        )
        return model, train_sequential_model

    raise ValueError(f"Unknown model name: {model_name}")


def run_single_model(
    model_name: str,
    bundle: NetflixDatasetBundle,
    cfg: Dict[str, Any],
    device: torch.device,
    output_dir: Path,
    epochs_override: Optional[int] = None,
    skip_existing: bool = False,
    refit_full: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    """Train one base model.

    Protocol (no information from probe is ever used for fitting or model selection):
      1. Fit on `train`, early-stop on `val`; val predictions -> blender training data.
      2. Probe predictions use train ∪ val as user history (HISTORY_MODELS), or, with
         refit_full, come from a fresh model refit on train ∪ val for `best_epoch` epochs.
    """
    result_path = output_dir / "metrics" / f"{model_name}_result.json"
    pred_probe_path = output_dir / "predictions" / f"{model_name}_probe.npy"
    if skip_existing and result_path.exists() and pred_probe_path.exists():
        print(f"[SKIP] {model_name} already finished ({result_path}).", flush=True)
        return None

    t_cfg = cfg["training"]
    m_cfg = cfg["models"][model_name]
    seed = int(cfg["project"]["seed"])
    if refit_full is None:
        refit_full = bool(t_cfg.get("refit_on_train_val", False))
    use_context = bool(t_cfg.get("probe_context_with_val", True)) and model_name in HISTORY_MODELS

    def merged() -> NetflixDatasetBundle:
        # Cached on the bundle so a multi-model run builds it only once
        if getattr(bundle, "_merged_with_val", None) is None:
            print("  Building train ∪ val bundle for probe scoring...", flush=True)
            bundle._merged_with_val = bundle.merged_with_val()
        return bundle._merged_with_val

    seed_everything(seed)
    model, train_fn = build_model(model_name, bundle, cfg)
    summary = train_fn(
        model_name, model, bundle, m_cfg, t_cfg, device, output_dir, epochs_override,
        probe_context=merged() if (use_context and not refit_full) else None,
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if refit_full and summary["best_epoch"] > 0:
        full = merged()
        seed_everything(seed)
        model, train_fn = build_model(model_name, full, cfg)
        refit = train_fn(
            model_name, model, full, m_cfg, t_cfg, device, output_dir,
            epochs_override=summary["best_epoch"],
            refit=True,
            schedule_epochs=int(epochs_override or m_cfg["epochs"]),
        )
        del model
        pred_dir = output_dir / "predictions"
        np.save(pred_dir / f"{model_name}_probe_trainonly.npy", np.load(pred_probe_path))
        np.save(pred_probe_path, refit["probe_preds"].astype(np.float32))
        summary["probe_metrics_train_only"] = summary["probe_metrics"]
        summary["probe_metrics"] = refit["probe_metrics"]
        summary["refit_train_time_sec"] = refit["train_time_sec"]
        summary["probe_protocol"] = f"refit on train+val for best_epoch={summary['best_epoch']}"
        with open(result_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Netflix Prize Rating Prediction experiments.")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=BASE_MODELS + ["ensemble", "report", "all"],
        help="Model family to train, or 'ensemble', 'report', 'all'.",
    )
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--sample", action="store_true", help="Use processed_sample subset.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs count.")
    parser.add_argument("--device", type=str, default=None, help="Override device (cuda/cpu).")
    parser.add_argument(
        "--refit-full",
        action="store_true",
        help="After early stopping on val, refit on train+val for best_epoch epochs to score probe "
        "(BellKor protocol; ~2x training time).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip models whose result JSON and probe predictions already exist.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_dir = resolve_data_dir(cfg, data_dir=args.data_dir, use_sample=args.sample)
    output_dir = resolve_output_dir(cfg, output_dir=args.output_dir)
    device = resolve_device(args.device or cfg["training"]["device"])

    print(f"Data directory  : {data_dir}", flush=True)
    print(f"Output directory: {output_dir}", flush=True)
    print(f"Compute device  : {device}", flush=True)

    bundle = NetflixDatasetBundle(data_dir)
    print(
        f"Loaded dataset: users={bundle.num_users:,}, movies={bundle.num_movies:,}, "
        f"train={len(bundle.train):,}, val={len(bundle.val):,}, probe={len(bundle.probe):,}",
        flush=True,
    )

    refit = True if args.refit_full else None
    if args.model == "all":
        for m in BASE_MODELS:
            run_single_model(
                m, bundle, cfg, device, output_dir,
                epochs_override=args.epochs, skip_existing=args.skip_existing,
                refit_full=refit,
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        run_ensemble_blending(BASE_MODELS, bundle, cfg, output_dir)
        generate_full_report(bundle, cfg, output_dir)
    elif args.model == "ensemble":
        run_ensemble_blending(BASE_MODELS, bundle, cfg, output_dir)
    elif args.model == "report":
        generate_full_report(bundle, cfg, output_dir)
    else:
        run_single_model(
            args.model, bundle, cfg, device, output_dir,
            epochs_override=args.epochs, skip_existing=args.skip_existing,
            refit_full=refit,
        )


if __name__ == "__main__":
    main()
