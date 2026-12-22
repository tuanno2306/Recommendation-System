"""End-to-end CPU smoke test covering all 5 model families + ablation + ensemble + report.

Also verifies strict causality of CausalRatingTransformer (perturbing future tokens
must have ZERO impact on earlier hidden states and predictions).
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import numpy as np
import torch

from src.config import load_config, project_root
from src.data.loaders import NetflixDatasetBundle
from src.evaluation.report import generate_full_report
from src.models.ensemble import run_ensemble_blending
from src.models.seq_transformer import CausalRatingTransformer
from src.run_experiment import BASE_MODELS, run_single_model


def test_causal_mask_zero_future_leakage() -> None:
    print("[Unit Test] Checking CausalRatingTransformer strict causality...", flush=True)
    torch.manual_seed(0)
    model = CausalRatingTransformer(
        num_users=10, num_movies=50, global_mean=3.5, d_model=32, n_heads=2, n_layers=2, max_seq_len=16, dropout=0.0
    )
    model.eval()
    h_m = torch.randint(0, 50, (2, 10))
    h_r = torch.randint(1, 6, (2, 10))

    h_m_perturbed = h_m.clone()
    h_r_perturbed = h_r.clone()
    # Mutate all tokens strictly AFTER position 4
    h_m_perturbed[:, 5:] = (h_m_perturbed[:, 5:] + 7) % 50
    h_r_perturbed[:, 5:] = (h_r_perturbed[:, 5:] % 5) + 1

    with torch.no_grad():
        s1 = model.encode_history(h_m, h_r)
        s2 = model.encode_history(h_m_perturbed, h_r_perturbed)

    max_diff_past = float((s1[:, :5, :] - s2[:, :5, :]).abs().max().item())
    max_diff_future = float((s1[:, 5:, :] - s2[:, 5:, :]).abs().max().item())
    assert max_diff_past < 1e-6, f"Causal leakage detected! Past state changed by {max_diff_past}"
    assert max_diff_future > 1e-4, "Future states unexpectedly identical!"

    # Also verify all-padding (cold user) produces finite states (no NaN)
    pad_m = torch.full((2, 4), 50, dtype=torch.long)
    pad_r = torch.zeros((2, 4), dtype=torch.long)
    with torch.no_grad():
        s_pad = model.encode_history(pad_m, pad_r)
    assert torch.isfinite(s_pad).all(), "NaN/Inf detected on all-padded sequence!"
    print(f"  [PASS] Past max diff={max_diff_past:.2e}, Future max diff={max_diff_future:.3f}, Cold-user finite=True")


def main() -> None:
    t0 = time.time()
    test_causal_mask_zero_future_leakage()

    cfg = load_config()
    root = project_root()
    sample_dir = root / cfg["paths"]["sample_dir"]
    smoke_out = root / "outputs" / "smoke_test"
    if smoke_out.exists():
        shutil.rmtree(smoke_out)
    smoke_out.mkdir(parents=True, exist_ok=True)

    # Tune tiny hyperparams ONLY in memory for fast CPU verification
    cfg["models"]["biased_mf"]["embedding_dim"] = 32
    cfg["models"]["timemf"]["embedding_dim"] = 32
    cfg["models"]["svdpp"]["embedding_dim"] = 32
    cfg["models"]["svdpp"]["max_implicit_hist"] = 32
    cfg["models"]["timesvdpp"]["embedding_dim"] = 32
    cfg["models"]["timesvdpp"]["max_implicit_hist"] = 32
    cfg["models"]["deep_autorec"]["hidden_dims"] = [128, 64]
    cfg["models"]["deep_autorec"]["dense_refeed_steps"] = 1
    cfg["models"]["seq_transformer"]["d_model"] = 32
    cfg["models"]["seq_transformer"]["n_heads"] = 2
    cfg["models"]["seq_transformer"]["n_layers"] = 1
    cfg["models"]["seq_transformer"]["max_seq_len"] = 32
    cfg["training"]["use_amp"] = False

    bundle = NetflixDatasetBundle(sample_dir)
    device = torch.device("cpu")

    for m in BASE_MODELS:
        res = run_single_model(m, bundle, cfg, device, smoke_out, epochs_override=2)
        assert res is not None
        assert np.isfinite(res["val_metrics"]["rmse"]), f"Non-finite Val RMSE for {m}"
        assert np.isfinite(res["probe_metrics"]["rmse"]), f"Non-finite Probe RMSE for {m}"
        # Confirm predictions exist and contain no NaNs
        vp = np.load(smoke_out / "predictions" / f"{m}_val.npy")
        pp = np.load(smoke_out / "predictions" / f"{m}_probe.npy")
        assert np.isfinite(vp).all() and np.isfinite(pp).all(), f"NaN predictions in {m}"

    ens = run_ensemble_blending(BASE_MODELS, bundle, cfg, smoke_out)
    for k, v in ens.items():
        assert np.isfinite(v["probe_metrics"]["rmse"]), f"Non-finite Ensemble RMSE for {k}"

    report_dir = generate_full_report(bundle, cfg, smoke_out)
    expected_files = [
        "summary_table.md",
        "summary_table.csv",
        "ablation_timesvdpp.md",
        "slice_analysis.md",
        "slice_analysis.json",
        "case_study.md",
        "learning_curves.png",
        "model_comparison.png",
        "slice_analysis.png",
        "ensemble_weights.png",
    ]
    for fn in expected_files:
        p = report_dir / fn
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty report file: {p}"

    print(f"\n[ALL SMOKE TESTS PASSED] Completed in {time.time() - t0:.1f}s! Report: {report_dir}")


if __name__ == "__main__":
    main()
