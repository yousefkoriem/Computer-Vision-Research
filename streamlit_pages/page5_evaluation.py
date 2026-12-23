"""Page 5: Unified Evaluation, Cross-Model Comparison, and Side-by-Side Inference."""

import pandas as pd
import streamlit as st
from PIL import Image

from src.st_inference import (
    EVAL_DIR,
    FIGURES_DIR,
    MODEL_SPECS,
    load_eval_tables,
    run_inference,
)

st.title("5. Unified Evaluation & Cross-Model Comparison")
st.markdown(
    "All three detectors were scored on the identical locked **SHEL5K test set** "
    "(**753 images**, **3,057 head boxes**: 2,312 `helmeted_head` + 745 `unhelmeted_head`) "
    "using `pycocotools.cocoeval.COCOeval` (`maxDets=[1, 10, 300]`) and validation-frozen macro-F1 thresholds."
)

metrics_df, runtime_df, thresholds, env_json = load_eval_tables()
name_map = {"retinanet": "RetinaNet-R50-FPN", "yolo11": "YOLO11s", "rtdetr": "RT-DETR-L"}

# Highlight KPI Banner
k1, k2, k3, k4 = st.columns(4)
k1.metric("Highest mAP@50–95", "0.6335", "RT-DETR-L (+0.0427 vs YOLO11s)")
k2.metric("Highest Unhelmeted Recall", "88.46%", "RT-DETR-L (659 TP / 86 FN)")
k3.metric("Fastest Throughput (T4)", "74.2 FPS", "YOLO11s (13.47 ms median)")
k4.metric("Smallest Model", "9.43 M", "YOLO11s (10.78 GFLOPs)")

st.divider()

# Table 1: Detection Quality
st.subheader("Locked Test-Set Detection Quality (`metrics.csv`)")
det_view = pd.DataFrame(
    {
        "Model": metrics_df["model"].map(name_map),
        "Val. Conf.": metrics_df["threshold"].map(lambda v: f"{v:.3f}"),
        "mAP@50": metrics_df["mAP_50"].map(lambda v: f"{v:.4f}"),
        "mAP@50–95": metrics_df["mAP_50_95"].map(lambda v: f"{v:.4f}"),
        "AP_small": metrics_df["AP_small"].map(lambda v: f"{v:.4f}"),
        "AP (H)": metrics_df["helmeted_AP_50_95"].map(lambda v: f"{v:.4f}"),
        "AP (U)": metrics_df["unhelmeted_AP_50_95"].map(lambda v: f"{v:.4f}"),
        "H P / R / F1": [
            f"{r.helmeted_precision:.3f} / {r.helmeted_recall:.3f} / {r.helmeted_F1:.3f}"
            for r in metrics_df.itertuples()
        ],
        "U P / R / F1": [
            f"{r.unhelmeted_precision:.3f} / {r.unhelmeted_recall:.3f} / {r.unhelmeted_F1:.3f}"
            for r in metrics_df.itertuples()
        ],
        "Macro-F1": metrics_df["macro_F1"].map(lambda v: f"{v:.4f}"),
    }
)
st.dataframe(det_view, use_container_width=True, hide_index=True)

# Table 2: Runtime & Efficiency
st.subheader("Efficiency & NVIDIA Tesla T4 Runtime (`runtime.csv`, Batch Size 1)")
run_view = pd.DataFrame(
    {
        "Model": runtime_df["model"].map(name_map),
        "Params (M)": (runtime_df["parameters"] / 1e6).map(lambda v: f"{v:.2f}"),
        "GFLOPs (fvcore)": runtime_df["gflops_fvcore"].map(lambda v: f"{v:.2f}"),
        "FP32 Weights (MB)": runtime_df["weights_fp32_mb"].map(lambda v: f"{v:.2f}"),
        "Median Latency (ms)": runtime_df["latency_median_ms"].map(lambda v: f"{v:.2f}"),
        "FPS (Tesla T4)": runtime_df["fps"].map(lambda v: f"{v:.2f}"),
        "Timed Images": runtime_df["timed_images"],
        "GPU": runtime_df["gpu"],
    }
)
st.dataframe(run_view, use_container_width=True, hide_index=True)

dl1, dl2 = st.columns(2)
dl1.download_button(
    "Download `metrics.csv`",
    data=(EVAL_DIR / "metrics.csv").read_bytes(),
    file_name="metrics.csv",
    mime="text/csv",
)
dl2.download_button(
    "Download `runtime.csv`",
    data=(EVAL_DIR / "runtime.csv").read_bytes(),
    file_name="runtime.csv",
    mime="text/csv",
)

st.divider()

# High-Resolution Publication Figures
st.subheader("Comparative Visual Analysis")
fig_conv = FIGURES_DIR / "05_comparison" / "validation_convergence_all.png"
fig_pareto = FIGURES_DIR / "05_comparison" / "test_metrics_and_pareto.png"
fig_prf1 = FIGURES_DIR / "05_comparison" / "per_class_prf1_comparison.png"

if fig_pareto.exists():
    st.image(str(fig_pareto), caption="Locked Test-Set Detection Quality & Accuracy vs. Speed Pareto Frontier (Tesla T4)", use_container_width=True)
if fig_conv.exists():
    st.image(str(fig_conv), caption="Validation mAP@50–95 and mAP@50 Convergence Across Training Epochs", use_container_width=True)
if fig_prf1.exists():
    st.image(str(fig_prf1), caption="Per-Class Precision, Recall, and F1 Breakdown (IoU ≥ 0.50, Frozen Validation Thresholds)", use_container_width=True)

st.divider()

# Side-by-Side 3-Model Live Comparison
st.subheader("Side-by-Side Live Comparison (All 3 Models)")
cmp_file = st.file_uploader("Upload an image to compare RetinaNet-R50-FPN, YOLO11s, and RT-DETR-L side by side", type=["jpg", "jpeg", "png"], key="cmp_all")
if cmp_file is not None:
    pil_img = Image.open(cmp_file)
    cols = st.columns(3)
    for col, key in zip(cols, ("retinanet", "yolo11", "rtdetr")):
        spec = MODEL_SPECS[key]
        with col:
            with st.spinner(f"Running {spec['display_name']}..."):
                ann_img, df_det, lat_ms = run_inference(key, pil_img, conf_thresh=spec["default_conf"])
            n_h = int((df_det["class_id"] == 1).sum()) if not df_det.empty else 0
            n_u = int((df_det["class_id"] == 2).sum()) if not df_det.empty else 0
            st.image(ann_img, caption=f"{spec['display_name']} (conf ≥ {spec['default_conf']:.3f})", use_container_width=True)
            st.caption(f"Helmeted: **{n_h}** | Unhelmeted: **{n_u}** | Local time: **{lat_ms:.0f} ms**")
