"""Generate publication-grade, navy-themed (#1d3880) charts for the Canva presentation.

Uses exact results extracted from dmdmdm.ipynb (full 100.48M Netflix Prize Kaggle run).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

OUT_DIR = Path("/home/tuannoiuem/rcm_system/outputs/slide_charts")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Deck palette matching SlideSeminar slides 1-26
NAVY = "#1d3880"
ROYAL = "#2f5cc1"
STEEL = "#6990db"
LIGHT_BLUE = "#adc3ec"
BG_SOFT = "#eef3fb"
AMBER = "#d97706"
GOLD = "#b45309"
GREEN = "#15803d"
RED = "#dc2626"
DARK = "#111827"
MUTED = "#4b5563"
GRID = "#d1d9e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": GRID,
    "axes.linewidth": 0.9,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def make_chart1_benchmark_models() -> None:
    """All 10 trained models/ensembles: Probe RMSE & MAE + Netflix Prize benchmarks."""
    models = [
        "1. Bias Baseline",
        "4. DeepAutoRec",
        "3c. TimeSVD++",
        "2. Biased MF",
        "3a. TimeMF",
        "3b. SVD++",
        "5. Causal Transformer",
        "6b. Ensemble (NNLS)",
        "6a. Ensemble (Ridge)",
        "6c. Ensemble (Meta-GBDT)",
    ]
    probe_rmse = [0.9895, 0.9628, 0.9295, 0.9288, 0.9286, 0.9236, 0.9087, 0.8969, 0.8966, 0.8951]
    probe_mae =  [0.7724, 0.7616, 0.7161, 0.7137, 0.7142, 0.7123, 0.7002, 0.6915, 0.6914, 0.6900]

    colors = [
        "#94a3b8", "#64748b", STEEL, STEEL, STEEL, ROYAL,
        "#1e40af", "#e08b26", "#d97706", "#b45309"
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.2), dpi=300, gridspec_kw={"width_ratios": [1.35, 1.0]})
    y = np.arange(len(models))

    # Left: Probe RMSE horizontal bars
    bars1 = ax1.barh(y, probe_rmse, height=0.66, color=colors, edgecolor="none", zorder=3)
    ax1.axvline(0.9514, color=RED, linestyle="--", linewidth=1.8, zorder=4, label="Cinematch 2006 (0.9514)")
    ax1.axvline(0.8914, color="#7c3aed", linestyle="-.", linewidth=1.6, zorder=4, label="Simon Funk cuối 2006 (0.8914)")
    ax1.axvline(0.8567, color=GREEN, linestyle=":", linewidth=2.2, zorder=4, label="Vô địch $1M năm 2009 (0.8567)")

    for bar, val in zip(bars1, probe_rmse):
        fw = "bold" if val <= 0.91 else "normal"
        col = NAVY if val > 0.90 else "#92400e"
        ax1.text(val + 0.0025, bar.get_y() + bar.get_height() / 2, f"{val:.4f}",
                 va="center", ha="left", fontsize=10, fontweight=fw, color=col)

    ax1.set_yticks(y)
    ax1.set_yticklabels(models, fontsize=10.5, color=DARK)
    ax1.invert_yaxis()
    ax1.set_xlim(0.835, 1.025)
    ax1.set_xlabel("Probe RMSE (càng thấp càng tốt)", fontsize=11, fontweight="bold", color=DARK)
    ax1.set_title("So sánh Probe RMSE trên 1,408,395 lượt đánh giá", fontsize=12.5, fontweight="bold", color=NAVY, pad=12)
    ax1.grid(axis="x", color=GRID, linestyle="-", linewidth=0.7, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", fontsize=9.2, frameon=True, facecolor="white", edgecolor=GRID)

    # Right: Probe MAE horizontal bars
    bars2 = ax2.barh(y, probe_mae, height=0.66, color=colors, edgecolor="none", zorder=3)
    for bar, val in zip(bars2, probe_mae):
        fw = "bold" if val <= 0.701 else "normal"
        col = NAVY if val > 0.695 else "#92400e"
        ax2.text(val + 0.002, bar.get_y() + bar.get_height() / 2, f"{val:.4f}",
                 va="center", ha="left", fontsize=10, fontweight=fw, color=col)

    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.invert_yaxis()
    ax2.set_xlim(0.65, 0.805)
    ax2.set_xlabel("Probe MAE (càng thấp càng tốt)", fontsize=11, fontweight="bold", color=DARK)
    ax2.set_title("So sánh Probe MAE (sai số tuyệt đối)", fontsize=12.5, fontweight="bold", color=NAVY, pad=12)
    ax2.grid(axis="x", color=GRID, linestyle="-", linewidth=0.7, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(OUT_DIR / "chart1_benchmark_models.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_chart2_vs_champion() -> None:
    """Direct visual comparison: Our Models vs Netflix Prize Historical Milestones ($1M Winner)."""
    entries = [
        ("Bias Baseline\n(Nhóm — Probe)", 0.9895, "ours_base"),
        ("Netflix Cinematch\n(Hệ thống gốc 2006)", 0.9514, "ref_cm"),
        ("Biased MF / FunkSVD\n(Nhóm — Probe)", 0.9288, "ours"),
        ("SVD++ (+Implicit)\n(Nhóm — Probe)", 0.9236, "ours"),
        ("Causal Transformer\n(Nhóm — Đơn lẻ tốt nhất)", 0.9087, "ours_star"),
        ("Ensemble Meta-GBDT\n(Nhóm — Probe Test)", 0.8951, "ours_best"),
        ("Simon Funk SVD\n(Top 3 cuối 2006 — Quiz)", 0.8914, "hist"),
        ("KorBell\n(Vô địch Tiến bộ 2007)", 0.8712, "hist"),
        ("BellKor in BigChaos\n(Vô địch Tiến bộ 2008)", 0.8616, "hist"),
        ("BellKor's Pragmatic Chaos\n(VÔ ĐỊCH $1,000,000 — 2009)", 0.8567, "champ"),
    ]

    labels = [e[0] for e in entries]
    vals = [e[1] for e in entries]
    kinds = [e[2] for e in entries]

    palette = {
        "ours_base": "#94a3b8",
        "ref_cm": RED,
        "ours": STEEL,
        "ours_star": ROYAL,
        "ours_best": AMBER,
        "hist": "#334155",
        "champ": GREEN,
    }
    bar_colors = [palette[k] for k in kinds]

    fig, ax = plt.subplots(figsize=(10.8, 6.8), dpi=300)
    y = np.arange(len(entries))
    bars = ax.barh(y, vals, height=0.66, color=bar_colors, edgecolor="none", zorder=3)

    # Highlight band around our best result and $1M winner
    ax.axvline(0.9514, color=RED, linestyle="--", linewidth=1.3, alpha=0.6, zorder=2)
    ax.axvline(0.8567, color=GREEN, linestyle="--", linewidth=1.6, alpha=0.8, zorder=2)

    for idx, (bar, val, kind) in enumerate(zip(bars, vals, kinds)):
        if kind == "ref_cm":
            tag = f"{val:.4f}  (Mốc 0%)"
        elif kind == "champ":
            tag = f"{val:.4f}  (+10.06% vs Test 0.9525)"
        else:
            imp = (0.9514 - val) / 0.9514 * 100.0
            tag = f"{val:.4f}  ({imp:+.2f}%)"
        fw = "bold" if kind in ("ours_best", "champ", "ours_star", "ref_cm") else "normal"
        col = GREEN if kind == "champ" else ("#b45309" if kind == "ours_best" else (RED if kind == "ref_cm" else DARK))
        ax.text(val + 0.0025, bar.get_y() + bar.get_height() / 2, tag,
                va="center", ha="left", fontsize=9.8, fontweight=fw, color=col)

    # Gap annotation placed cleanly in open white space on the right
    ax.annotate(
        "Còn cách Vô địch $1M:\n0.0384 RMSE\n(nhưng đã vượt xa\nCinematch +5.92%)",
        xy=(0.8951, 5.0),
        xytext=(0.992, 5.5),
        fontsize=9.0,
        fontweight="bold",
        color="#92400e",
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#fffbeb", edgecolor=AMBER, linewidth=1.2),
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.6, connectionstyle="arc3,rad=-0.12"),
    )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.8, color=DARK)
    ax.invert_yaxis()
    ax.set_xlim(0.79, 1.055)
    ax.set_xlabel("RMSE (càng thấp càng tốt) & % cải thiện so với Cinematch (0.9514)", fontsize=10.5, fontweight="bold", color=DARK)
    ax.set_title("Đối chiếu Kết quả của Nhóm với Các Mốc Lịch sử Netflix Prize (2006–2009)", fontsize=12.2, fontweight="bold", color=NAVY, pad=12)
    ax.grid(axis="x", color=GRID, linewidth=0.7, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend patches
    from matplotlib.patches import Patch
    legend_handles = [
        Patch(facecolor=AMBER, label="Kết quả tốt nhất của nhóm (Meta-GBDT: 0.8951)"),
        Patch(facecolor=ROYAL, label="Các mô hình đơn lẻ của nhóm"),
        Patch(facecolor=RED, label="Netflix Cinematch gốc (2006)"),
        Patch(facecolor="#334155", label="Các mốc BXH 2006–2008"),
        Patch(facecolor=GREEN, label="Nhà vô địch $1,000,000 (2009)"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=8.8, frameon=True, facecolor="white", edgecolor=GRID)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "chart2_vs_champion_timeline.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_chart3_ablation_and_efficiency() -> None:
    """Left: TimeSVD++ Ablation Study; Right: Parameter Efficiency vs Probe RMSE."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=300)

    # Left: Ablation Study
    ab_labels = ["Biased MF\n(Gốc)", "TimeMF\n(+Time)", "SVD++\n(+Implicit)", "TimeSVD++\n(Full)", "Causal\nTransformer"]
    ab_val = [0.8970, 0.8926, 0.8919, 0.8926, 0.8787]
    ab_probe = [0.9288, 0.9286, 0.9236, 0.9295, 0.9087]

    x = np.arange(len(ab_labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, ab_val, width=w, color=LIGHT_BLUE, edgecolor=NAVY, linewidth=0.8, label="Val RMSE", zorder=3)
    b2 = ax1.bar(x + w / 2, ab_probe, width=w, color=[STEEL, STEEL, ROYAL, "#64748b", AMBER], edgecolor="none", label="Probe RMSE", zorder=3)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.0018, f"{h:.4f}",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=DARK)

    ax1.set_xticks(x)
    ax1.set_xticklabels(ab_labels, fontsize=9.8, color=DARK)
    ax1.set_ylim(0.86, 0.948)
    ax1.set_ylabel("RMSE", fontsize=10.5, fontweight="bold", color=DARK)
    ax1.set_title("Ablation Study (Time & Implicit) vs. Causal Transformer", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax1.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(fontsize=9.2, frameon=True, facecolor="white", edgecolor=GRID)

    # Right: Parameter Efficiency (Millions of params vs Probe RMSE)
    eff_models = [
        ("Bias Baseline", 0.50, 0.9895, "#94a3b8", (12, -4)),
        ("DeepAutoRec", 18.48, 0.9628, "#64748b", (12, -4)),
        ("Biased MF (64.2M)", 64.24, 0.9288, STEEL, (-42, 14)),
        ("TimeMF (65.3M)", 65.25, 0.9286, STEEL, (-40, -18)),
        ("SVD++ (50.0M)", 50.01, 0.9236, ROYAL, (-48, -18)),
        ("TimeSVD++ (51.0M)", 51.02, 0.9295, "#475569", (-78, 12)),
        ("Causal Transformer\n(5.38M params, 531 MB VRAM)", 5.38, 0.9087, AMBER, (14, -6)),
    ]
    for name, pm, rmse, col, offset in eff_models:
        sz = 260 if "Causal" in name else 130
        edge = "#92400e" if "Causal" in name else "white"
        ax2.scatter(pm, rmse, s=sz, color=col, edgecolor=edge, linewidth=1.6, zorder=4)
        fw = "bold" if "Causal" in name else "normal"
        ax2.annotate(
            name,
            xy=(pm, rmse),
            xytext=offset,
            textcoords="offset points",
            fontsize=8.8,
            fontweight=fw,
            color="#92400e" if "Causal" in name else DARK,
        )

    ax2.set_xlabel("Số lượng tham số (Triệu tham số)", fontsize=10.5, fontweight="bold", color=DARK)
    ax2.set_ylabel("Probe RMSE (càng thấp càng tốt)", fontsize=10.5, fontweight="bold", color=DARK)
    ax2.set_title("Hiệu quả Tham số: Độ chính xác vs. Kích thước Mô hình", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax2.set_xlim(-3, 75)
    ax2.set_ylim(0.895, 1.005)
    ax2.grid(True, color=GRID, linewidth=0.7, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(OUT_DIR / "chart3_ablation_efficiency.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_chart4_slice_and_ensemble() -> None:
    """Left: Probe RMSE by User Activity; Right: Ridge Ensemble Contribution Weights."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=300, gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Left: Slice by User Activity
    buckets = ["Cold User\n(< 20 ratings)", "Medium User\n(20 – 200 ratings)", "Heavy User\n(> 200 ratings)"]
    series = [
        ("Bias Baseline", [1.0648, 1.0098, 0.9153], "#94a3b8"),
        ("Biased MF", [1.0591, 0.9442, 0.8338], LIGHT_BLUE),
        ("SVD++", [1.0439, 0.9379, 0.8363], STEEL),
        ("Causal Transformer", [1.0024, 0.9254, 0.8313], ROYAL),
        ("Ensemble (Meta-GBDT)", [0.9941, 0.9133, 0.8117], AMBER),
    ]
    x = np.arange(len(buckets))
    w = 0.155
    for i, (label, vals, col) in enumerate(series):
        offset = (i - (len(series) - 1) / 2.0) * w
        bars = ax1.bar(x + offset, vals, width=w, color=col, label=label, zorder=3)
        if label in ("Causal Transformer", "Ensemble (Meta-GBDT)"):
            for bar, v in zip(bars, vals):
                ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.005, f"{v:.3f}",
                         ha="center", va="bottom", fontsize=7.8, fontweight="bold",
                         color="#92400e" if "Ensemble" in label else NAVY, rotation=0)

    ax1.set_xticks(x)
    ax1.set_xticklabels(buckets, fontsize=10, color=DARK)
    ax1.set_ylim(0.75, 1.12)
    ax1.set_ylabel("Probe RMSE (càng thấp càng tốt)", fontsize=10.5, fontweight="bold", color=DARK)
    ax1.set_title("Phân tích Lỗi theo Mức độ Hoạt động của Người dùng", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax1.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper right", fontsize=8.8, frameon=True, facecolor="white", edgecolor=GRID)

    # Right: Ensemble Ridge Weights
    w_names = [
        "Causal Transformer",
        "TimeMF (+Time)",
        "SVD++ (+Implicit)",
        "DeepAutoRec",
        "TimeSVD++ (Full)",
        "Biased MF",
        "Bias Baseline",
    ]
    w_vals = [0.544, 0.138, 0.124, 0.111, 0.107, 0.073, -0.067]
    w_cols = [AMBER, ROYAL, ROYAL, STEEL, STEEL, LIGHT_BLUE, "#94a3b8"]

    y = np.arange(len(w_names))
    bars = ax2.barh(y, w_vals, height=0.62, color=w_cols, zorder=3)
    ax2.axvline(0.0, color=DARK, linewidth=1.0, zorder=4)
    for bar, v in zip(bars, w_vals):
        ha = "left" if v >= 0 else "right"
        dx = 0.012 if v >= 0 else -0.012
        ax2.text(v + dx, bar.get_y() + bar.get_height() / 2, f"{v:+.3f}",
                 va="center", ha=ha, fontsize=9.5,
                 fontweight="bold" if v > 0.5 else "normal",
                 color="#92400e" if v > 0.5 else DARK)

    ax2.set_yticks(y)
    ax2.set_yticklabels(w_names, fontsize=9.8, color=DARK)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.18, 0.68)
    ax2.set_xlabel("Trọng số tổ hợp tuyến tính (Ridge Blending)", fontsize=10.5, fontweight="bold", color=DARK)
    ax2.set_title("Đóng góp của từng Họ Mô hình trong Ensemble", fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
    ax2.grid(axis="x", color=GRID, linewidth=0.7, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=2.0)
    fig.savefig(OUT_DIR / "chart4_slice_and_ensemble.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_chart1_benchmark_models()
    make_chart2_vs_champion()
    make_chart3_ablation_and_efficiency()
    make_chart4_slice_and_ensemble()
    print("Generated 4 presentation charts in", OUT_DIR)
