"""Automated thesis/research report and high-DPI plot generator."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.loaders import NetflixDatasetBundle
from src.training.metrics import compute_regression_metrics, compute_slice_analysis

DISPLAY_NAMES = {
    "bias_baseline": "1. Bias Baseline",
    "biased_mf": "2. Biased MF",
    "timemf": "3a. TimeMF (+Time)",
    "svdpp": "3b. SVD++ (+Implicit)",
    "timesvdpp": "3c. TimeSVD++ (Full)",
    "deep_autorec": "4. DeepAutoRec",
    "seq_transformer": "5. Causal Transformer",
    "ensemble_ridge": "6a. Ensemble (Ridge)",
    "ensemble_nnls": "6b. Ensemble (NNLS)",
    "ensemble_gbdt": "6c. Ensemble (Meta-GBDT)",
}

MODEL_ORDER = [
    "bias_baseline",
    "biased_mf",
    "timemf",
    "svdpp",
    "timesvdpp",
    "deep_autorec",
    "seq_transformer",
    "ensemble_ridge",
    "ensemble_nnls",
    "ensemble_gbdt",
]


def _load_available_results(metric_dir: Path) -> Dict[str, Dict[str, Any]]:
    results: Dict[str, Dict[str, Any]] = {}
    for name in MODEL_ORDER:
        p = metric_dir / f"{name}_result.json"
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                results[name] = json.load(f)
    return results


def _plot_learning_curves(results: Dict[str, Dict[str, Any]], report_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=300)
    plotted = False
    for name, res in results.items():
        hist = res.get("history")
        if not hist:
            continue
        plotted = True
        ep = [h["epoch"] for h in hist]
        tr = [h["train_rmse"] for h in hist]
        va = [h["val_rmse"] for h in hist]
        label = DISPLAY_NAMES.get(name, name)
        axes[0].plot(ep, tr, marker="o", markersize=3, linewidth=1.8, label=label)
        axes[1].plot(ep, va, marker="o", markersize=3, linewidth=1.8, label=label)

    if not plotted:
        plt.close(fig)
        return

    axes[0].set_title("Training RMSE by Epoch")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("RMSE")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Validation RMSE by Epoch")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("RMSE")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(report_dir / "learning_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_model_comparison(
    results: Dict[str, Dict[str, Any]],
    cinematch_rmse: float,
    grand_prize_rmse: float,
    report_dir: Path,
) -> None:
    names = list(results.keys())
    if not names:
        return
    labels = [DISPLAY_NAMES.get(n, n) for n in names]
    probe_rmse = [results[n]["probe_metrics"]["rmse"] for n in names]
    probe_mae = [results[n]["probe_metrics"]["mae"] for n in names]
    colors = ["#2b7bba" if not n.startswith("ensemble_") else "#d95f02" for n in names]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300)

    # Probe RMSE bar chart
    x = np.arange(len(names))
    bars = axes[0].bar(x, probe_rmse, color=colors, edgecolor="black", linewidth=0.5)
    axes[0].axhline(cinematch_rmse, color="#e41a1c", linestyle="--", linewidth=1.4, label=f"Cinematch ({cinematch_rmse:.4f})")
    axes[0].axhline(grand_prize_rmse, color="#4daf4a", linestyle=":", linewidth=1.6, label=f"Grand Prize ({grand_prize_rmse:.4f})")
    for bar, val in zip(bars, probe_rmse):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.003, f"{val:.4f}", ha="center", va="bottom", fontsize=7.5, rotation=35)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=32, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Probe RMSE (lower is better)")
    axes[0].set_title("Model Comparison — Probe (Test) RMSE")
    ymin = max(0.0, min(min(probe_rmse), grand_prize_rmse) - 0.04)
    ymax = max(max(probe_rmse), cinematch_rmse) + 0.05
    axes[0].set_ylim(ymin, ymax)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    # Probe MAE bar chart
    bars2 = axes[1].bar(x, probe_mae, color=colors, edgecolor="black", linewidth=0.5)
    for bar, val in zip(bars2, probe_mae):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.003, f"{val:.4f}", ha="center", va="bottom", fontsize=7.5, rotation=35)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=32, ha="right", fontsize=8.5)
    axes[1].set_ylabel("Probe MAE (lower is better)")
    axes[1].set_title("Model Comparison — Probe (Test) MAE")
    axes[1].set_ylim(max(0.0, min(probe_mae) - 0.04), max(probe_mae) + 0.05)
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(report_dir / "model_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_slice_analysis(
    slice_results: Dict[str, Dict[str, Any]],
    report_dir: Path,
) -> None:
    if not slice_results:
        return
    # Focus on key representative families + best ensemble for visual readability
    preferred = [
        "bias_baseline",
        "biased_mf",
        "timesvdpp",
        "deep_autorec",
        "seq_transformer",
        "ensemble_ridge",
        "ensemble_gbdt",
    ]
    chosen = [m for m in preferred if m in slice_results]
    if not chosen:
        chosen = list(slice_results.keys())[:6]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), dpi=300)
    for ax, dim_key, title in [
        (axes[0], "user_activity", "Probe RMSE by User Activity"),
        (axes[1], "movie_popularity", "Probe RMSE by Movie Popularity"),
    ]:
        buckets = list(slice_results[chosen[0]][dim_key].keys())
        x = np.arange(len(buckets))
        width = 0.8 / max(len(chosen), 1)
        for idx, m in enumerate(chosen):
            vals = [slice_results[m][dim_key][b]["rmse"] for b in buckets]
            offset = (idx - (len(chosen) - 1) / 2.0) * width
            ax.bar(x + offset, vals, width=width, label=DISPLAY_NAMES.get(m, m))
        ax.set_xticks(x)
        ax.set_xticklabels(buckets, fontsize=9)
        ax.set_ylabel("RMSE")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(report_dir / "slice_analysis.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_ensemble_weights(results: Dict[str, Dict[str, Any]], report_dir: Path) -> None:
    ridge = results.get("ensemble_ridge")
    nnls_r = results.get("ensemble_nnls")
    if not ridge and not nnls_r:
        return

    base_models = (ridge or nnls_r)["base_models"]
    labels = [DISPLAY_NAMES.get(m, m) for m in base_models]
    x = np.arange(len(base_models))

    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=300)
    width = 0.36
    if ridge:
        w_r = [ridge["weights"][m] for m in base_models]
        ax.bar(x - width / 2, w_r, width=width, label=f"Ridge (alpha={ridge['best_alpha']})")
    if nnls_r:
        w_n = [nnls_r["weights"][m] for m in base_models]
        ax.bar(x + width / 2, w_n, width=width, label="NNLS (Non-negative)")

    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8.5)
    ax.set_ylabel("Blending Weight")
    ax.set_title("Model Family Contribution Weights in Linear Ensembles")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(report_dir / "ensemble_weights.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _write_case_study(
    bundle: NetflixDatasetBundle,
    pred_dir: Path,
    model_names: List[str],
    report_dir: Path,
    num_examples: int = 15,
) -> None:
    """Create a qualitative Markdown table comparing predictions on real movie titles."""
    if not model_names or len(bundle.probe) == 0:
        return
    preds_map = {}
    for m in model_names:
        p = pred_dir / f"{m}_probe.npy"
        if p.exists():
            preds_map[m] = np.clip(np.load(p), 1.0, 5.0)
    if not preds_map:
        return

    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(bundle.probe), size=min(num_examples, len(bundle.probe)), replace=False)
    sample_idx.sort()

    cols = list(preds_map.keys())
    header = ["Raw UserID", "User #Train", "Movie Title (Year)", "True"] + [
        DISPLAY_NAMES.get(c, c) for c in cols
    ]

    lines = [
        "# Case Study: Qualitative Comparison on Probe Set\n",
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    for idx in sample_idx:
        u = int(bundle.probe.user[idx])
        m = int(bundle.probe.movie[idx])
        r = int(bundle.probe.rating[idx])
        raw_u = int(bundle.user_id_raw[u])
        u_cnt = int(bundle.user_train_counts[u])
        m_info = bundle.movies[m]
        yr = m_info["year"] if m_info["year"] is not None else "N/A"
        title = str(m_info["title"]).replace("|", "/")[:42]
        row = [str(raw_u), str(u_cnt), f"{title} ({yr})", f"**{r}**"]
        for c in cols:
            row.append(f"{float(preds_map[c][idx]):.2f}")
        lines.append("| " + " | ".join(row) + " |")

    with open(report_dir / "case_study.md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def generate_full_report(
    bundle: NetflixDatasetBundle,
    cfg: Dict[str, Any],
    output_dir: Path,
) -> Path:
    """Generate complete Markdown/CSV tables, ablation summary, slice analysis, and PNG plots."""
    metric_dir = output_dir / "metrics"
    pred_dir = output_dir / "predictions"
    report_dir = output_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    results = _load_available_results(metric_dir)
    if not results:
        raise RuntimeError(f"No model result JSON files found in {metric_dir}")

    cinematch = float(cfg["benchmarks"]["cinematch_quiz_rmse"])
    grand_prize = float(cfg["benchmarks"]["grand_prize_quiz_rmse"])
    baseline_rmse = results["bias_baseline"]["probe_metrics"]["rmse"] if "bias_baseline" in results else None

    clip_min = float(cfg["training"].get("clip_min", 1.0))
    clip_max = float(cfg["training"].get("clip_max", 5.0))

    # 1. Summary Table (Markdown + CSV)
    rows = []
    for name, res in results.items():
        vm = res["val_metrics"]
        pm = res["probe_metrics"]
        imp_cm = (cinematch - pm["rmse"]) / cinematch * 100.0
        imp_base = (
            (baseline_rmse - pm["rmse"]) / baseline_rmse * 100.0
            if baseline_rmse is not None
            else 0.0
        )
        rows.append(
            {
                "model": DISPLAY_NAMES.get(name, name),
                "model_key": name,
                "val_rmse": vm["rmse"],
                "probe_rmse": pm["rmse"],
                "probe_mae": pm["mae"],
                "probe_r2": pm["r2"],
                "vs_cinematch_pct": imp_cm,
                "vs_baseline_pct": imp_base,
                "params": res.get("num_params", 0),
                "train_sec": res.get("train_time_sec", 0.0),
                "peak_vram_mb": res.get("peak_vram_mb", 0.0),
            }
        )

    csv_path = report_dir / "summary_table.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_lines = [
        "# Benchmark Summary — Netflix Prize Rating Prediction\n",
        f"- Dataset: `{'SAMPLE' if bundle.meta.get('is_sample') else 'FULL NETFLIX PRIZE'}` "
        f"(Users: `{bundle.num_users:,}`, Movies: `{bundle.num_movies:,}`, "
        f"Train: `{len(bundle.train):,}`, Val: `{len(bundle.val):,}`, Probe: `{len(bundle.probe):,}`)",
        f"- Reference Cinematch RMSE: `{cinematch:.4f}` | Grand Prize Target: `{grand_prize:.4f}`\n",
        "| Model | Val RMSE | Probe RMSE | Probe MAE | Probe R² | vs Cinematch | vs Baseline | Params | Train Time (s) | Peak VRAM (MB) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['model']} | {r['val_rmse']:.4f} | **{r['probe_rmse']:.4f}** | {r['probe_mae']:.4f} | "
            f"{r['probe_r2']:.4f} | {r['vs_cinematch_pct']:+.2f}% | {r['vs_baseline_pct']:+.2f}% | "
            f"{r['params']:,} | {r['train_sec']:.1f} | {r['peak_vram_mb']:.0f} |"
        )
    with open(report_dir / "summary_table.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    # 2. Ablation Study Table (BiasedMF -> TimeMF / SVD++ -> TimeSVD++)
    ablation_keys = ["biased_mf", "timemf", "svdpp", "timesvdpp"]
    ablation_avail = [k for k in ablation_keys if k in results]
    if ablation_avail:
        ab_lines = [
            "# Ablation Study: Temporal Dynamics & Implicit Feedback\n",
            "| Variant | Temporal Dynamics | Implicit Feedback | Val RMSE | Probe RMSE | Probe MAE | Δ Probe RMSE vs BiasedMF |",
            "| :--- | :---: | :---: | ---: | ---: | ---: | ---: |",
        ]
        mf_rmse = results["biased_mf"]["probe_metrics"]["rmse"] if "biased_mf" in results else None
        flags = {
            "biased_mf": ("No", "No"),
            "timemf": ("Yes", "No"),
            "svdpp": ("No", "Yes"),
            "timesvdpp": ("Yes", "Yes"),
        }
        for k in ablation_avail:
            pr = results[k]["probe_metrics"]["rmse"]
            delta_str = f"{pr - mf_rmse:+.4f}" if mf_rmse is not None else "—"
            t_flag, i_flag = flags[k]
            ab_lines.append(
                f"| {DISPLAY_NAMES[k]} | {t_flag} | {i_flag} | "
                f"{results[k]['val_metrics']['rmse']:.4f} | **{pr:.4f}** | "
                f"{results[k]['probe_metrics']['mae']:.4f} | {delta_str} |"
            )
        with open(report_dir / "ablation_timesvdpp.md", "w", encoding="utf-8") as f:
            f.write("\n".join(ab_lines) + "\n")

    # 3. Slice Analysis across all models
    slice_results: Dict[str, Any] = {}
    for name in results:
        p_path = pred_dir / f"{name}_probe.npy"
        if p_path.exists():
            preds = np.load(p_path)
            slice_results[name] = compute_slice_analysis(bundle, bundle.probe, preds, clip_min, clip_max)

    with open(report_dir / "slice_analysis.json", "w", encoding="utf-8") as f:
        json.dump(slice_results, f, indent=2)

    if slice_results:
        sl_lines = ["# Probe Error Slice Analysis (RMSE)\n"]
        for dim_key, title in [
            ("user_activity", "## 1. By User Activity"),
            ("movie_popularity", "## 2. By Movie Popularity"),
            ("true_rating", "## 3. By True Star Rating"),
            ("year", "## 4. By Calendar Year"),
        ]:
            sl_lines.append(title + "\n")
            first_model = next(iter(slice_results))
            buckets = list(slice_results[first_model][dim_key].keys())
            sl_lines.append("| Model | " + " | ".join(buckets) + " |")
            sl_lines.append("| :--- | " + " | ".join(["---:"] * len(buckets)) + " |")
            for name, sr in slice_results.items():
                vals = [
                    f"{sr[dim_key][b]['rmse']:.4f}" if not np.isnan(sr[dim_key][b]["rmse"]) else "N/A"
                    for b in buckets
                ]
                sl_lines.append(f"| {DISPLAY_NAMES.get(name, name)} | " + " | ".join(vals) + " |")
            sl_lines.append("")
        with open(report_dir / "slice_analysis.md", "w", encoding="utf-8") as f:
            f.write("\n".join(sl_lines))

    # 4. Qualitative Case Study
    _write_case_study(bundle, pred_dir, list(results.keys()), report_dir)

    # 5. High-DPI Plots
    _plot_learning_curves(results, report_dir)
    _plot_model_comparison(results, cinematch, grand_prize, report_dir)
    _plot_slice_analysis(slice_results, report_dir)
    _plot_ensemble_weights(results, report_dir)

    print(f"\n=== Research reports & plots generated at: {report_dir} ===", flush=True)
    return report_dir
