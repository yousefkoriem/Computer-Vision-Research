"""Page 1: Dataset Preprocessing, Quality Control, and Interactive Letterbox Demo."""

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.st_inference import IMG_SIZE, PAD_RGB, letterbox_rgb, load_eval_tables

st.title("1. Dataset Preprocessing & Quality Control (`SHEL5K_processed_v1.0`)")
st.markdown(
    "All three detectors share the exact same frozen SHEL5K head-level dataset "
    "(Mendeley Data v4, DOI `10.17632/9rcv8mm682.4`, CC BY 4.0) with two operational classes: "
    "**`helmeted_head`** (COCO ID `1` / YOLO `0`) and **`unhelmeted_head`** (COCO ID `2` / YOLO `1`)."
)

_, _, _, env_json = load_eval_tables()

# Top QC KPIs
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Total Images", "5,000", "0 excluded")
k2.metric("Exact Duplicates (SHA-256)", "0", "Verified")
k3.metric("64-bit pHash Groups", "4,890", "104 multi-image")
k4.metric("helmeted_head Boxes", "16,048", "72.4%")
k5.metric("unhelmeted_head Boxes", "6,120", "27.6% (2.62:1)")

st.divider()

# Split Breakdown Table & Visualization
st.subheader("Leakage-Safe Grouped Stratified Split (`StratifiedGroupKFold`, 20 folds, seed 42)")
split_df = pd.DataFrame(
    [
        {"Split": "Train (folds 0–13)", "Images": 3497, "Total Boxes": 15782, "helmeted_head": 11397, "unhelmeted_head": 4385, "helmeted_only": 2662, "unhelmeted_only": 307, "both": 498, "neither": 30},
        {"Split": "Validation (folds 14–16)", "Images": 750, "Total Boxes": 3329, "helmeted_head": 2339, "unhelmeted_head": 990, "helmeted_only": 553, "unhelmeted_only": 69, "both": 122, "neither": 6},
        {"Split": "Locked Test (folds 17–19)", "Images": 753, "Total Boxes": 3057, "helmeted_head": 2312, "unhelmeted_head": 745, "helmeted_only": 597, "unhelmeted_only": 53, "both": 94, "neither": 9},
    ]
)

col_tbl, col_fig = st.columns([1.15, 1.0])
with col_tbl:
    st.dataframe(split_df, use_container_width=True, hide_index=True)
    with st.expander("View Full Frozen Dataset Audit (`dataset_info`)"):
        st.code(env_json.get("dataset_info", ""), language="text")

with col_fig:
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    x = np.arange(len(split_df))
    w = 0.34
    ax.bar(x - w / 2, split_df["helmeted_head"], w, label="helmeted_head", color="#16a34a", edgecolor="black", lw=0.4)
    ax.bar(x + w / 2, split_df["unhelmeted_head"], w, label="unhelmeted_head", color="#dc2626", edgecolor="black", lw=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(["Train\n(3,497)", "Val\n(750)", "Locked Test\n(753)"])
    ax.set_ylabel("Head Bounding Boxes")
    ax.set_title("Class Balance Across Frozen SHEL5K Splits")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

st.divider()

# Preprocessing & Augmentation Protocol Summary
st.subheader("Shared Preprocessing & Harmonized Training Augmentations")
p1, p2 = st.columns(2)
with p1:
    st.markdown(
        """
        **Deterministic Geometry (All Models)**
        - Aspect-ratio-preserving **640 × 640 letterbox** (`cv2.INTER_LINEAR`)
        - Constant padding color **`RGB (114, 114, 114)`**
        - Master COCO boxes stored in original pixel coordinates; predicted boxes un-letterboxed before evaluation
        """
    )
with p2:
    st.markdown(
        """
        **Harmonized Training Augmentations**
        - Horizontal flip (`p = 0.5`), translation (`±10%`), scale (`±20%`)
        - Albumentations `RandomBrightnessContrast(0.2, 0.2, p=0.5)`
        - Disabled unshared defaults: `mosaic`, `mixup`, `cutmix`, `hsv_*`, `copy_paste`, `flipud`, `perspective`, `erasing`
        """
    )

st.divider()

# Interactive Letterbox & Augmentation Previewer
st.subheader("Interactive 640 × 640 Letterbox & Augmentation Preview")
demo_file = st.file_uploader("Upload any image to preview the exact preprocessing pipeline", type=["jpg", "jpeg", "png"], key="prep_demo")
c_opt1, c_opt2, c_opt3 = st.columns(3)
do_flip = c_opt1.checkbox("Apply Horizontal Flip", value=False)
bright = c_opt2.slider("Brightness Factor", 0.80, 1.20, 1.00, 0.02)
contrast = c_opt3.slider("Contrast Factor", 0.80, 1.20, 1.00, 0.02)

if demo_file is not None:
    pil_in = Image.open(demo_file).convert("RGB")
    rgb_in = np.array(pil_in)
    lb_img, sc, (px, py) = letterbox_rgb(rgb_in, IMG_SIZE)

    aug_img = lb_img.copy()
    if do_flip:
        aug_img = aug_img[:, ::-1, :]
    aug_img = np.clip((aug_img.astype(np.float32) - 127.5) * contrast + 127.5 * bright, 0, 255).astype(np.uint8)

    ic1, ic2, ic3 = st.columns(3)
    ic1.image(rgb_in, caption=f"Original ({rgb_in.shape[1]}×{rgb_in.shape[0]})", use_container_width=True)
    ic2.image(lb_img, caption=f"Letterbox 640×640 (scale={sc:.3f}, pad=({px:.0f}, {py:.0f}))", use_container_width=True)
    ic3.image(aug_img, caption="Augmented Training Input (640×640)", use_container_width=True)
else:
    st.caption("Upload a sample construction-site photo above to see how letterboxing and harmonized augmentations transform it.")
