"""Shared model loading, inference, preprocessing preview, and artifact utilities for the Streamlit UI."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

IMG_SIZE = int(os.getenv("IMG_SIZE", "640"))
PAD_RGB = (114, 114, 114)

ARTIFACTS_DIR = ROOT / os.getenv("ARTIFACTS_DIR", "artifacts")
FIGURES_DIR = ROOT / os.getenv("FIGURES_DIR", "artifacts/figures")
EVAL_DIR = ROOT / os.getenv("EVAL_DIR", "artifacts/evaluation/final_comparison")
PAPER_PDF = ROOT / "paper" / "ieee_compsoc_helmet_detection.pdf"

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "retinanet": {
        "display_name": "RetinaNet-R50-FPN",
        "family": "One-Stage CNN (Random Init.)",
        "framework": "TorchVision",
        "weights_path": ROOT / os.getenv("RETINANET_WEIGHTS", "artifacts/saved_models/retinanet_r50_fpn/best_model.pth"),
        "info_path": ARTIFACTS_DIR / "saved_models" / "retinanet_r50_fpn" / "model_info.txt",
        "log_path": ARTIFACTS_DIR / "evaluation" / "retinanet_r50_fpn_seed42" / "training_log.csv",
        "fig_path": FIGURES_DIR / "02_retinanet" / "training_curves.png",
        "default_conf": float(os.getenv("RETINANET_CONF", "0.478")),
        "color": "#1f77b4",
    },
    "yolo11": {
        "display_name": "YOLO11s",
        "family": "One-Stage Anchor-Free CNN (COCO Pretrained)",
        "framework": "Ultralytics",
        "weights_path": ROOT / os.getenv("YOLO11_WEIGHTS", "artifacts/saved_models/yolo11s/best_model.pt"),
        "info_path": ARTIFACTS_DIR / "saved_models" / "yolo11s" / "model_info.txt",
        "log_path": ARTIFACTS_DIR / "evaluation" / "yolo11s_seed42" / "training_log.csv",
        "fig_path": FIGURES_DIR / "03_yolo11s" / "validation_curves.png",
        "default_conf": float(os.getenv("YOLO11_CONF", "0.356")),
        "color": "#ff7f0e",
    },
    "rtdetr": {
        "display_name": "RT-DETR-L",
        "family": "Hybrid CNN-Transformer (COCO Pretrained, NMS-Free)",
        "framework": "Ultralytics",
        "weights_path": ROOT / os.getenv("RTDETR_WEIGHTS", "artifacts/saved_models/rtdetr_l/best_model.pt"),
        "info_path": ARTIFACTS_DIR / "saved_models" / "rtdetr_l" / "model_info.txt",
        "log_path": ARTIFACTS_DIR / "evaluation" / "rtdetr_l_seed42" / "training_log.csv",
        "fig_path": FIGURES_DIR / "04_rtdetr" / "validation_curves.png",
        "default_conf": float(os.getenv("RTDETR_CONF", "0.620")),
        "color": "#7b2cbf",
    },
}

CLASS_NAMES = {1: "helmeted_head", 2: "unhelmeted_head"}
CLASS_COLORS = {1: (22, 163, 74), 2: (220, 38, 38)}  # Green = helmeted, Red = unhelmeted


def letterbox_rgb(img_rgb: np.ndarray, size: int = IMG_SIZE) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """640x640 aspect-ratio-preserving letterbox with RGB(114,114,114) padding and bilinear interpolation."""
    h, w = img_rgb.shape[:2]
    scale = min(size / h, size / w)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    pad_w = (size - new_w) / 2.0
    pad_h = (size - new_h) / 2.0
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    try:
        import cv2

        resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=PAD_RGB)
    except ImportError:
        resized_pil = Image.fromarray(img_rgb).resize((new_w, new_h), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (new_w + left + right, new_h + top + bottom), PAD_RGB)
        canvas.paste(resized_pil, (left, top))
        padded = np.asarray(canvas)
    return padded, scale, (float(left), float(top))


def unletterbox_xyxy(boxes: np.ndarray, scale: float, pad: Tuple[float, float], orig_w: int, orig_h: int) -> np.ndarray:
    if len(boxes) == 0:
        return boxes.astype(np.float32).reshape(0, 4)
    out = boxes.astype(np.float32).copy()
    out[:, [0, 2]] = np.clip((out[:, [0, 2]] - pad[0]) / scale, 0, orig_w)
    out[:, [1, 3]] = np.clip((out[:, [1, 3]] - pad[1]) / scale, 0, orig_h)
    return out


@st.cache_data
def load_eval_tables() -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, float], Dict[str, Any]]:
    metrics = pd.read_csv(EVAL_DIR / "metrics.csv")
    runtime = pd.read_csv(EVAL_DIR / "runtime.csv")
    thresholds = json.loads((EVAL_DIR / "thresholds.json").read_text(encoding="utf-8"))
    env_json = json.loads((EVAL_DIR / "eval_environment.json").read_text(encoding="utf-8"))
    return metrics, runtime, thresholds, env_json


@st.cache_resource(show_spinner="Loading trained model weights...")
def load_trained_model(model_key: str):
    """Load RetinaNet-R50-FPN, YOLO11s, or RT-DETR-L from artifacts/saved_models/."""
    import torch

    spec = MODEL_SPECS[model_key]
    ckpt = Path(spec["weights_path"])
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found at {ckpt}")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if model_key == "retinanet":
        from torchvision.models.detection import retinanet_resnet50_fpn

        model = retinanet_resnet50_fpn(
            weights=None,
            weights_backbone=None,
            num_classes=3,
            trainable_backbone_layers=5,
            min_size=IMG_SIZE,
            max_size=IMG_SIZE,
            score_thresh=0.001,
            nms_thresh=0.7,
            detections_per_img=300,
        )
        state = torch.load(str(ckpt), map_location="cpu", weights_only=True)
        if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
            state = state["model"]
        model.load_state_dict(state, strict=True)
        model.to(device).eval()
        return {"kind": "retinanet", "model": model, "device": device}

    if model_key == "yolo11":
        from ultralytics import YOLO

        return {"kind": "yolo11", "model": YOLO(str(ckpt)), "device": device}

    if model_key == "rtdetr":
        from ultralytics import RTDETR

        return {"kind": "rtdetr", "model": RTDETR(str(ckpt)), "device": device}

    raise ValueError(f"Unknown model key: {model_key}")


def run_inference(model_key: str, pil_image: Image.Image, conf_thresh: float) -> Tuple[np.ndarray, pd.DataFrame, float]:
    """Run head-level safety helmet inference on a PIL image and return annotated RGB, DataFrame, and latency (ms)."""
    import torch

    bundle = load_trained_model(model_key)
    rgb = np.array(pil_image.convert("RGB"))
    orig_h, orig_w = rgb.shape[:2]
    lb_img, scale, pad = letterbox_rgb(rgb, IMG_SIZE)

    detections: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    if bundle["kind"] == "retinanet":
        tensor = torch.from_numpy(lb_img).permute(2, 0, 1).float().div(255.0).to(bundle["device"])
        with torch.no_grad():
            out = bundle["model"]([tensor])[0]
        boxes_lb = out["boxes"].detach().cpu().numpy()
        scores = out["scores"].detach().cpu().numpy()
        labels = out["labels"].detach().cpu().numpy()
        keep = scores >= conf_thresh
        boxes_orig = unletterbox_xyxy(boxes_lb[keep], scale, pad, orig_w, orig_h)
        for box, sc, lbl in zip(boxes_orig, scores[keep], labels[keep]):
            cid = int(lbl)
            if cid in CLASS_NAMES:
                detections.append(
                    {
                        "class_id": cid,
                        "class_name": CLASS_NAMES[cid],
                        "confidence": float(sc),
                        "x1": int(round(box[0])),
                        "y1": int(round(box[1])),
                        "x2": int(round(box[2])),
                        "y2": int(round(box[3])),
                    }
                )
    else:
        kwargs: Dict[str, Any] = {
            "source": lb_img[:, :, ::-1],  # Ultralytics expects BGR ndarray
            "imgsz": IMG_SIZE,
            "rect": False,
            "conf": conf_thresh,
            "max_det": 300,
            "verbose": False,
        }
        if bundle["kind"] == "yolo11":
            kwargs["iou"] = 0.7
            kwargs["agnostic_nms"] = False
        res = bundle["model"].predict(**kwargs)[0]
        if res.boxes is not None and len(res.boxes) > 0:
            boxes_lb = res.boxes.xyxy.cpu().numpy()
            scores = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            boxes_orig = unletterbox_xyxy(boxes_lb, scale, pad, orig_w, orig_h)
            for box, sc, cls_id in zip(boxes_orig, scores, clss):
                cid = int(cls_id) + 1  # YOLO 0->1 (helmeted_head), 1->2 (unhelmeted_head)
                if cid in CLASS_NAMES:
                    detections.append(
                        {
                            "class_id": cid,
                            "class_name": CLASS_NAMES[cid],
                            "confidence": float(sc),
                            "x1": int(round(box[0])),
                            "y1": int(round(box[1])),
                            "x2": int(round(box[2])),
                            "y2": int(round(box[3])),
                        }
                    )

    latency_ms = (time.perf_counter() - t0) * 1000.0

    annotated = rgb.copy()
    thickness = max(2, int(round(min(orig_h, orig_w) / 280)))
    font_scale = max(0.45, min(orig_h, orig_w) / 1100.0)
    try:
        import cv2

        for d in detections:
            col = CLASS_COLORS[d["class_id"]]
            cv2.rectangle(annotated, (d["x1"], d["y1"]), (d["x2"], d["y2"]), col, thickness)
            tag = f"{'Helmet' if d['class_id'] == 1 else 'No Helmet'} {d['confidence']:.2f}"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            y_top = max(0, d["y1"] - th - 6)
            cv2.rectangle(annotated, (d["x1"], y_top), (d["x1"] + tw + 6, y_top + th + 6), col, -1)
            cv2.putText(
                annotated, tag, (d["x1"] + 3, y_top + th + 2),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA
            )
    except ImportError:
        canvas = Image.fromarray(annotated)
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default()
        for d in detections:
            col = CLASS_COLORS[d["class_id"]]
            draw.rectangle([d["x1"], d["y1"], d["x2"], d["y2"]], outline=col, width=thickness)
            tag = f"{'Helmet' if d['class_id'] == 1 else 'No Helmet'} {d['confidence']:.2f}"
            tb = draw.textbbox((0, 0), tag, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            y_top = max(0, d["y1"] - th - 6)
            draw.rectangle([d["x1"], y_top, d["x1"] + tw + 6, y_top + th + 6], fill=col)
            draw.text((d["x1"] + 3, y_top + 2), tag, fill=(255, 255, 255), font=font)
        annotated = np.asarray(canvas)

    df = pd.DataFrame(detections)
    if not df.empty:
        df = df.sort_values("confidence", ascending=False).reset_index(drop=True)
    return annotated, df, latency_ms


def render_model_page(model_key: str, architecture_summary: str, extra_notes: str = "") -> None:
    """Reusable 2-tab page template (Tab 1: Model & Training, Tab 2: Live Inference) for Pages 2, 3, and 4."""
    spec = MODEL_SPECS[model_key]
    metrics_df, runtime_df, _, _ = load_eval_tables()
    m_row = metrics_df[metrics_df["model"] == model_key].iloc[0]
    r_row = runtime_df[runtime_df["model"] == model_key].iloc[0]

    st.title(f"{spec['display_name']} — {spec['family']}")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Test mAP@50–95", f"{m_row['mAP_50_95']:.4f}")
    c2.metric("Test mAP@50", f"{m_row['mAP_50']:.4f}")
    c3.metric("Unhelmeted Recall", f"{m_row['unhelmeted_recall']*100:.2f}%")
    c4.metric("Macro-F1", f"{m_row['macro_F1']:.4f}")
    c5.metric("Tesla T4 FPS", f"{r_row['fps']:.1f}")

    tab_model, tab_infer = st.tabs(["Model & Training", "Live Inference"])

    with tab_model:
        st.subheader("Architecture & Training Configuration")
        st.markdown(architecture_summary)
        if extra_notes:
            st.info(extra_notes)

        col_a, col_b = st.columns([1.2, 1.0])
        with col_a:
            st.markdown("**Model & Runtime Specifications**")
            spec_table = pd.DataFrame(
                [
                    ("Framework", spec["framework"]),
                    ("Parameters", f"{r_row['parameters'] / 1e6:.2f} M"),
                    ("GFLOPs (fvcore @ 640×640)", f"{r_row['gflops_fvcore']:.2f}"),
                    ("FP32 Weights Size", f"{r_row['weights_fp32_mb']:.2f} MB"),
                    ("Median Latency (T4, batch 1)", f"{r_row['latency_median_ms']:.2f} ms"),
                    ("Frozen Val. Conf. Threshold", f"{m_row['threshold']:.3f}"),
                ],
                columns=["Property", "Value"],
            )
            st.dataframe(spec_table, use_container_width=True, hide_index=True)

        with col_b:
            if spec["info_path"].exists():
                st.markdown("**Recorded Run Metadata (`model_info.txt`)**")
                st.code(spec["info_path"].read_text(encoding="utf-8"), language="text")

        st.subheader("Training & Validation Curves")
        if spec["fig_path"].exists():
            st.image(str(spec["fig_path"]), use_container_width=True)
        if spec["log_path"].exists():
            with st.expander("View Raw Epoch Log (`training_log.csv`)"):
                st.dataframe(pd.read_csv(spec["log_path"]), use_container_width=True)

        if model_key == "yolo11":
            batch_imgs = sorted((ARTIFACTS_DIR / "evaluation" / "yolo11s_seed42").glob("train_batch*.jpg"))
            if batch_imgs:
                st.subheader("Training Batch Samples (Harmonized Augmentations)")
                bcols = st.columns(len(batch_imgs))
                for bc, bp in zip(bcols, batch_imgs):
                    bc.image(str(bp), caption=bp.name, use_container_width=True)

    with tab_infer:
        st.subheader(f"Run Live Head-Level Helmet Detection ({spec['display_name']})")
        col_ctrl1, col_ctrl2 = st.columns([2, 1])
        with col_ctrl1:
            uploaded = st.file_uploader(
                "Upload a construction-site image (JPG / PNG)",
                type=["jpg", "jpeg", "png"],
                key=f"upload_{model_key}",
            )
        with col_ctrl2:
            conf = st.slider(
                "Confidence Threshold (default = validation-frozen)",
                min_value=0.05,
                max_value=0.95,
                value=float(spec["default_conf"]),
                step=0.01,
                key=f"conf_{model_key}",
            )

        if uploaded is not None:
            pil_img = Image.open(uploaded)
            with st.spinner(f"Running {spec['display_name']} inference..."):
                annotated, det_df, lat_ms = run_inference(model_key, pil_img, conf_thresh=conf)

            n_h = int((det_df["class_id"] == 1).sum()) if not det_df.empty else 0
            n_u = int((det_df["class_id"] == 2).sum()) if not det_df.empty else 0
            total = n_h + n_u
            comp_rate = (100.0 * n_h / total) if total > 0 else 100.0

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Helmeted Heads", n_h)
            k2.metric("Unhelmeted Heads", n_u, delta=f"{n_u} alert(s)" if n_u > 0 else "Safe", delta_color="inverse" if n_u > 0 else "normal")
            k3.metric("Compliance Rate", f"{comp_rate:.1f}%")
            k4.metric("Local Inference Time", f"{lat_ms:.1f} ms")

            img_c1, img_c2 = st.columns(2)
            img_c1.image(pil_img, caption="Original Image", use_container_width=True)
            img_c2.image(annotated, caption=f"{spec['display_name']} Detections (conf ≥ {conf:.2f})", use_container_width=True)

            if not det_df.empty:
                st.markdown("**Detected Heads**")
                st.dataframe(det_df[["class_name", "confidence", "x1", "y1", "x2", "y2"]], use_container_width=True, hide_index=True)
            else:
                st.info("No heads detected above the current confidence threshold. Try lowering the threshold.")
        else:
            st.info(f"Upload an image above to run live inference with **{spec['display_name']}** (`{spec['weights_path'].name}`).")
