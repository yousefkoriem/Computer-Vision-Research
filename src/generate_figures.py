"""Generate 300-DPI publication & Streamlit figures from real SHEL5K training logs and evaluation results."""

from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "artifacts" / "evaluation"
FIG_DIR = ROOT / "artifacts" / "figures"
PAPER_FIG_DIR = ROOT / "paper" / "figures"
PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)

# Clean academic styling
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

COLORS = {
    "RetinaNet-R50-FPN": "#1f77b4",
    "YOLO11s": "#ff7f0e",
    "RT-DETR-L": "#7b2cbf",
}
NAME_MAP = {
    "retinanet": "RetinaNet-R50-FPN",
    "yolo11": "YOLO11s",
    "rtdetr": "RT-DETR-L",
}

# Load real logs & evaluation CSVs
rn_log = pd.read_csv(EVAL_DIR / "retinanet_r50_fpn_seed42" / "training_log.csv")
yo_log = pd.read_csv(EVAL_DIR / "yolo11s_seed42" / "training_log.csv")
rt_log = pd.read_csv(EVAL_DIR / "rtdetr_l_seed42" / "training_log.csv")

# Strip whitespace from Ultralytics CSV column headers if any
yo_log.columns = [c.strip() for c in yo_log.columns]
rt_log.columns = [c.strip() for c in rt_log.columns]

metrics_df = pd.read_csv(EVAL_DIR / "final_comparison" / "metrics.csv")
runtime_df = pd.read_csv(EVAL_DIR / "final_comparison" / "runtime.csv")
metrics_df["Model"] = metrics_df["model"].map(NAME_MAP)
runtime_df["Model"] = runtime_df["model"].map(NAME_MAP)

# ---------------------------------------------------------------------------
# 1. RetinaNet individual curves (Streamlit)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
axes[0].plot(rn_log["epoch"], rn_log["train_loss"], color=COLORS["RetinaNet-R50-FPN"], lw=1.8, label="Total Loss")
axes[0].plot(rn_log["epoch"], rn_log["loss_cls"], color="#4e79a7", ls="--", lw=1.3, label="Focal Cls Loss")
axes[0].plot(rn_log["epoch"], rn_log["loss_bbox"], color="#59a14f", ls=":", lw=1.3, label="BBox Loss")
axes[0].axvline(67, color="gray", ls="--", lw=1.0, label="Ep 67: 2xT4 DDP")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Training Loss")
axes[0].set_title("RetinaNet-R50-FPN (Random Init.) Training Losses")
axes[0].legend()
axes[0].grid(alpha=0.25)

axes[1].plot(rn_log["epoch"], rn_log["val_map_50_95"], color=COLORS["RetinaNet-R50-FPN"], lw=2.0, label="Val mAP@50-95")
axes[1].plot(rn_log["epoch"], rn_log["ap_helmeted_head"], color="#2ca02c", ls="--", lw=1.4, label="AP helmeted_head")
axes[1].plot(rn_log["epoch"], rn_log["ap_unhelmeted_head"], color="#d62728", ls="-.", lw=1.4, label="AP unhelmeted_head")
axes[1].axvline(94, color="black", ls=":", lw=1.3, label="Selected Ep 94 (0.5150)")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Validation AP (COCOeval)")
axes[1].set_title("RetinaNet-R50-FPN Validation Convergence")
axes[1].legend()
axes[1].grid(alpha=0.25)
plt.tight_layout()
plt.savefig(FIG_DIR / "02_retinanet" / "training_curves.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------
# 2. YOLO11s individual curves (Streamlit)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
axes[0].plot(yo_log["epoch"], yo_log["train/box_loss"], color=COLORS["YOLO11s"], lw=1.6, label="Box Loss")
axes[0].plot(yo_log["epoch"], yo_log["train/cls_loss"], color="#d62728", ls="--", lw=1.5, label="Cls Loss")
axes[0].plot(yo_log["epoch"], yo_log["train/dfl_loss"], color="#2ca02c", ls=":", lw=1.5, label="DFL Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Training Loss")
axes[0].set_title("YOLO11s (COCO Pretrained) Training Losses")
axes[0].legend()
axes[0].grid(alpha=0.25)

axes[1].plot(yo_log["epoch"], yo_log["metrics/mAP50-95(B)"], color=COLORS["YOLO11s"], lw=2.0, label="Val mAP@50-95")
axes[1].plot(yo_log["epoch"], yo_log["metrics/mAP50(B)"], color="#2ca02c", ls="--", lw=1.6, label="Val mAP@50")
axes[1].axvline(38, color="black", ls=":", lw=1.3, label="Selected Ep 38 (0.5943)")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Validation AP (Ultralytics)")
axes[1].set_title("YOLO11s Validation Convergence (Early Stop Ep 58)")
axes[1].legend()
axes[1].grid(alpha=0.25)
plt.tight_layout()
plt.savefig(FIG_DIR / "03_yolo11s" / "validation_curves.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------
# 3. RT-DETR-L individual curves (Streamlit)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
axes[0].plot(rt_log["epoch"], rt_log["train/giou_loss"], color=COLORS["RT-DETR-L"], lw=1.6, label="GIoU Loss")
axes[0].plot(rt_log["epoch"], rt_log["train/cls_loss"], color="#d62728", ls="--", lw=1.5, label="Cls Loss")
axes[0].plot(rt_log["epoch"], rt_log["train/l1_loss"], color="#2ca02c", ls=":", lw=1.5, label="L1 Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Training Loss")
axes[0].set_title("RT-DETR-L (COCO Pretrained, FP32) Training Losses")
axes[0].legend()
axes[0].grid(alpha=0.25)

axes[1].plot(rt_log["epoch"], rt_log["metrics/mAP50-95(B)"], color=COLORS["RT-DETR-L"], lw=2.0, label="Val mAP@50-95")
axes[1].plot(rt_log["epoch"], rt_log["metrics/mAP50(B)"], color="#2ca02c", ls="--", lw=1.6, label="Val mAP@50")
axes[1].axvline(9, color="black", ls=":", lw=1.3, label="Selected Ep 9 (0.6332)")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Validation AP (Ultralytics)")
axes[1].set_title("RT-DETR-L Validation Convergence (Early Stop Ep 29)")
axes[1].legend()
axes[1].grid(alpha=0.25)
plt.tight_layout()
plt.savefig(FIG_DIR / "04_rtdetr" / "validation_curves.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------------
# 4. Unified 3-model Validation Convergence Curve (IEEE Paper Fig. 4 & Streamlit)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.2, 3.8))
axes[0].plot(rn_log["epoch"], rn_log["val_map_50_95"], color=COLORS["RetinaNet-R50-FPN"], lw=1.9, label="RetinaNet-R50-FPN (scratch, best ep 94)")
axes[0].plot(yo_log["epoch"], yo_log["metrics/mAP50-95(B)"], color=COLORS["YOLO11s"], lw=1.9, label="YOLO11s (COCO, best ep 38)")
axes[0].plot(rt_log["epoch"], rt_log["metrics/mAP50-95(B)"], color=COLORS["RT-DETR-L"], lw=1.9, label="RT-DETR-L (COCO, best ep 9)")
axes[0].scatter([94], [rn_log.loc[rn_log["epoch"] == 94, "val_map_50_95"].values[0]], color=COLORS["RetinaNet-R50-FPN"], zorder=5, s=42)
axes[0].scatter([38], [yo_log.loc[yo_log["epoch"] == 38, "metrics/mAP50-95(B)"].values[0]], color=COLORS["YOLO11s"], zorder=5, s=42)
axes[0].scatter([9], [rt_log.loc[rt_log["epoch"] == 9, "metrics/mAP50-95(B)"].values[0]], color=COLORS["RT-DETR-L"], zorder=5, s=42)
axes[0].set_xlabel("Training Epoch")
axes[0].set_ylabel("Validation mAP@50-95")
axes[0].set_title("(a) Validation mAP@50-95 Trajectory")
axes[0].set_ylim(0, 0.72)
axes[0].grid(alpha=0.25)
axes[0].legend(loc="lower right", frameon=True)

axes[1].plot(rn_log["epoch"], rn_log["val_map_50"], color=COLORS["RetinaNet-R50-FPN"], lw=1.9, label="RetinaNet-R50-FPN")
axes[1].plot(yo_log["epoch"], yo_log["metrics/mAP50(B)"], color=COLORS["YOLO11s"], lw=1.9, label="YOLO11s")
axes[1].plot(rt_log["epoch"], rt_log["metrics/mAP50(B)"], color=COLORS["RT-DETR-L"], lw=1.9, label="RT-DETR-L")
axes[1].set_xlabel("Training Epoch")
axes[1].set_ylabel("Validation mAP@50")
axes[1].set_title("(b) Validation mAP@50 Trajectory")
axes[1].set_ylim(0, 1.0)
axes[1].grid(alpha=0.25)
axes[1].legend(loc="lower right", frameon=True)

plt.tight_layout()
p_conv = FIG_DIR / "05_comparison" / "validation_convergence_all.png"
plt.savefig(p_conv, dpi=300, bbox_inches="tight")
shutil.copy2(p_conv, PAPER_FIG_DIR / "validation_convergence_all.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# 5. Locked Test Metrics & Accuracy-vs-Speed Pareto (IEEE Paper Fig. 5 & Streamlit)
# ---------------------------------------------------------------------------
merged = metrics_df.merge(runtime_df, on=["model", "Model"])
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1), gridspec_kw={"width_ratios": [1.35, 1.0]})

cols = ["mAP_50", "mAP_50_95", "AP_small", "helmeted_F1", "unhelmeted_recall", "macro_F1"]
labels = ["mAP@50", "mAP@50-95", "AP_small", "H F1", "U Recall", "Macro-F1"]
x = np.arange(len(cols))
w = 0.25
for i, (_, r) in enumerate(merged.iterrows()):
    vals = [r[c] for c in cols]
    bars = axes[0].bar(x + (i - 1) * w, vals, w, label=r["Model"], color=COLORS[r["Model"]], edgecolor="black", lw=0.4)
    for b in bars:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.0)
axes[0].set_xticks(x)
axes[0].set_xticklabels(labels)
axes[0].set_ylim(0, 1.09)
axes[0].set_ylabel("Locked SHEL5K Test Score")
axes[0].set_title("(a) Locked Test-Set Detection Quality")
axes[0].legend(loc="upper center", ncol=3, frameon=True, fontsize=7.6)
axes[0].grid(axis="y", alpha=0.25)

# Right panel: Accuracy vs Speed Pareto (Tesla T4)
for _, r in merged.iterrows():
    params_m = r["parameters"] / 1e6
    axes[1].scatter(
        r["fps"], r["mAP_50_95"], s=params_m * 11, color=COLORS[r["Model"]],
        alpha=0.85, edgecolors="black", linewidth=1.1, label=f"{r['Model']} ({params_m:.1f}M)"
    )
    dx, dy = (6, -18) if r["model"] == "yolo11" else (8, 5)
    axes[1].annotate(
        f"{r['Model']}\n{r['mAP_50_95']:.3f} mAP | {r['fps']:.1f} FPS\n({r['gflops_fvcore']:.1f} GFLOPs)",
        (r["fps"], r["mAP_50_95"]), textcoords="offset points", xytext=(dx, dy), fontsize=7.8
    )
axes[1].set_xlim(5, 96)
axes[1].set_ylim(0.49, 0.67)
axes[1].set_xlabel("End-to-End Throughput (FPS, Tesla T4, Batch 1)")
axes[1].set_ylabel("Locked Test mAP@50-95")
axes[1].set_title("(b) Accuracy vs. Speed Trade-Off (Size = Params)")
axes[1].grid(alpha=0.25)

plt.tight_layout()
p_pareto = FIG_DIR / "05_comparison" / "test_metrics_and_pareto.png"
plt.savefig(p_pareto, dpi=300, bbox_inches="tight")
shutil.copy2(p_pareto, PAPER_FIG_DIR / "test_metrics_and_pareto.png")
plt.close(fig)

# ---------------------------------------------------------------------------
# 6. Per-Class Precision / Recall / F1 Comparison (Streamlit)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0), sharey=True)
for ax, prefix, title in [
    (axes[0], "helmeted", "helmeted_head (n = 2,312 test boxes)"),
    (axes[1], "unhelmeted", "unhelmeted_head (n = 745 test boxes)"),
]:
    m_cols = [f"{prefix}_precision", f"{prefix}_recall", f"{prefix}_F1"]
    m_lbls = ["Precision", "Recall", "F1-Score"]
    xm = np.arange(len(m_cols))
    for i, (_, r) in enumerate(metrics_df.iterrows()):
        vals = [r[c] for c in m_cols]
        bars = ax.bar(xm + (i - 1) * w, vals, w, label=r["Model"], color=COLORS[r["Model"]], edgecolor="black", lw=0.4)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xm)
    ax.set_xticklabels(m_lbls)
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right", frameon=True)
axes[0].set_ylabel("Score (IoU >= 0.50, Frozen Val. Threshold)")
plt.tight_layout()
plt.savefig(FIG_DIR / "05_comparison" / "per_class_prf1_comparison.png", dpi=300, bbox_inches="tight")
plt.close(fig)

print("Generated all 6 high-resolution 300-DPI figures successfully!")
