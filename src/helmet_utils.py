"""Shared utilities for 6-Class SHEL5K Safety Helmet Detection research pipeline.

Supports all 6 extended SHEL5K v4 classes:
  1 (YOLO 0): helmet
  2 (YOLO 1): head
  3 (YOLO 2): head_with_helmet
  4 (YOLO 3): person_with_helmet
  5 (YOLO 4): person_without_helmet
  6 (YOLO 5): face
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Protocol Constants (Full 6-Class SHEL5K v4)
# ---------------------------------------------------------------------------
IMG_SIZE: int = 640
PAD_RGB: Tuple[int, int, int] = (114, 114, 114)
DEFAULT_SEED: int = 42

COCO_CATEGORIES: List[Dict[str, Any]] = [
    {"id": 1, "name": "helmet", "supercategory": "ppe"},
    {"id": 2, "name": "head", "supercategory": "head"},
    {"id": 3, "name": "head_with_helmet", "supercategory": "head"},
    {"id": 4, "name": "person_with_helmet", "supercategory": "person"},
    {"id": 5, "name": "person_without_helmet", "supercategory": "person"},
    {"id": 6, "name": "face", "supercategory": "head"},
]
NUM_CLASSES: int = len(COCO_CATEGORIES)  # 6 foreground classes (TorchVision uses 7 incl. background)
COCO_CLASS_IDS: Tuple[int, ...] = tuple(c["id"] for c in COCO_CATEGORIES)
COCO_ID_TO_NAME: Dict[int, str] = {c["id"]: c["name"] for c in COCO_CATEGORIES}
YOLO_TO_COCO: Dict[int, int] = {i: i + 1 for i in range(NUM_CLASSES)}
COCO_TO_YOLO: Dict[int, int] = {i + 1: i for i in range(NUM_CLASSES)}

# Canonical SHEL5K v4 XML label aliases -> COCO IDs 1..6
SHEL5K_LABEL_MAP: Dict[str, int] = {
    "helmet": 1,
    "head": 2,
    "unhelmeted_head": 2,
    "head with helmet": 3,
    "head_with_helmet": 3,
    "helmeted_head": 3,
    "person with helmet": 4,
    "person_with_helmet": 4,
    "person without helmet": 5,
    "person_without_helmet": 5,
    "person no helmet": 5,
    "person_no_helmet": 5,
    "face": 6,
}

# Distinct RGB colors for visual overlay rendering (COCO IDs 1..6)
CLASS_COLORS_RGB: Dict[int, Tuple[int, int, int]] = {
    1: (255, 193, 7),    # helmet: amber
    2: (220, 38, 38),    # head (unhelmeted): red
    3: (22, 163, 74),    # head_with_helmet: green
    4: (37, 99, 235),    # person_with_helmet: blue
    5: (234, 88, 12),    # person_without_helmet: orange-red
    6: (147, 51, 234),   # face: purple
}


def set_global_seed(seed: int = DEFAULT_SEED) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_project_paths(project_root: Path | str, seed: int = DEFAULT_SEED) -> Dict[str, Path]:
    """Return and ensure the canonical data/ and Streamlit-ready artifacts/ folder structure."""
    root = Path(project_root).resolve()
    art = root / "artifacts"
    proc = root / "data" / "processed" / "shel5k_6class"
    paths = {
        "root": root,
        "data_raw": root / "data" / "raw" / "SHEL5K",
        "data_processed": proc,
        "coco": proc / "coco",
        "yolo": proc / "yolo",
        "qc_audit": proc / "qc_audit",
        "data_external": root / "data" / "external" / "gdut_hwd_reannotated",
        # Streamlit-ready artifacts/ hierarchy
        "artifacts": art,
        "saved_processing": art / "saved_processing",
        "saved_qc_audit": art / "saved_processing" / "qc_audit",
        "models_retinanet": art / "saved_models" / "retinanet_r50_fpn",
        "models_yolo11s": art / "saved_models" / "yolo11s",
        "models_rtdetr": art / "saved_models" / "rtdetr_l",
        "fig_dataset": art / "figures" / "01_dataset",
        "fig_retinanet": art / "figures" / "02_retinanet",
        "fig_yolo11s": art / "figures" / "03_yolo11s",
        "fig_rtdetr": art / "figures" / "04_rtdetr",
        "fig_comparison": art / "figures" / "05_comparison",
        "out_retinanet": art / "evaluation" / f"retinanet_r50_fpn_seed{seed}",
        "out_yolo11s": art / "evaluation" / f"yolo11s_seed{seed}",
        "out_rtdetr": art / "evaluation" / f"rtdetr_l_seed{seed}",
        "out_final": art / "evaluation" / "final_comparison",
    }
    for key, p in paths.items():
        if key != "root":
            p.mkdir(parents=True, exist_ok=True)
    return paths


# ---------------------------------------------------------------------------
# Hashing & Near-Duplicate Grouping
# ---------------------------------------------------------------------------
def compute_sha256(file_path: Path | str) -> str:
    """Return hex SHA-256 hash of a file for exact duplicate detection."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash64(image_path: Path | str) -> int:
    """Compute a 64-bit difference perceptual hash (dHash) for near-duplicate grouping."""
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    resized = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for bit in diff.flatten():
        bits = (bits << 1) | int(bit)
    return bits


def hamming_distance64(h1: int, h2: int) -> int:
    """Hamming distance between two 64-bit integer hashes."""
    return int((h1 ^ h2).bit_count())


# ---------------------------------------------------------------------------
# Letterbox Geometry (640x640, RGB (114, 114, 114), OpenCV INTER_LINEAR)
# ---------------------------------------------------------------------------
def letterbox_image(
    img_rgb: np.ndarray,
    new_shape: int = IMG_SIZE,
    color: Tuple[int, int, int] = PAD_RGB,
) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    """Resize RGB image to new_shape x new_shape preserving aspect ratio with constant padding."""
    h, w = img_rgb.shape[:2]
    scale = min(new_shape / h, new_shape / w)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    pad_w = (new_shape - new_w) / 2.0
    pad_h = (new_shape - new_h) / 2.0

    resized = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    top = int(round(pad_h - 0.1))
    bottom = int(round(pad_h + 0.1))
    left = int(round(pad_w - 0.1))
    right = int(round(pad_w + 0.1))
    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, scale, (float(left), float(top))


def boxes_xyxy_to_letterbox(
    boxes_xyxy: np.ndarray,
    scale: float,
    pad: Tuple[float, float],
    new_shape: int = IMG_SIZE,
) -> np.ndarray:
    """Transform [x1, y1, x2, y2] boxes from original image coords to letterbox coords."""
    if len(boxes_xyxy) == 0:
        return boxes_xyxy.astype(np.float32).reshape(0, 4)
    out = boxes_xyxy.astype(np.float32).copy()
    out[:, [0, 2]] = np.clip(out[:, [0, 2]] * scale + pad[0], 0, new_shape)
    out[:, [1, 3]] = np.clip(out[:, [1, 3]] * scale + pad[1], 0, new_shape)
    return out


def unletterbox_boxes_xyxy(
    boxes_xyxy: np.ndarray,
    scale: float,
    pad: Tuple[float, float],
    orig_w: int,
    orig_h: int,
) -> np.ndarray:
    """Map [x1, y1, x2, y2] boxes from 640x640 letterbox coords back to original image coords."""
    if len(boxes_xyxy) == 0:
        return boxes_xyxy.astype(np.float32).reshape(0, 4)
    out = boxes_xyxy.astype(np.float32).copy()
    out[:, [0, 2]] = np.clip((out[:, [0, 2]] - pad[0]) / scale, 0, orig_w)
    out[:, [1, 3]] = np.clip((out[:, [1, 3]] - pad[1]) / scale, 0, orig_h)
    return out


def xyxy_to_coco_xywh(box: Sequence[float]) -> List[float]:
    x1, y1, x2, y2 = box
    return [float(x1), float(y1), float(max(0.0, x2 - x1)), float(max(0.0, y2 - y1))]


def coco_xywh_to_xyxy(box: Sequence[float]) -> List[float]:
    x, y, w, h = box
    return [float(x), float(y), float(x + w), float(y + h)]


# ---------------------------------------------------------------------------
# Unified COCO Evaluation (maxDets = [1, 10, 300], all 6 classes)
# ---------------------------------------------------------------------------
def run_coco_eval(
    gt_json_path: Path | str,
    predictions: List[Dict[str, Any]] | Path | str,
    max_dets: Tuple[int, int, int] = (1, 10, 300),
    image_ids: Optional[List[int]] = None,
    verbose: bool = False,
) -> Dict[str, float]:
    """Run pycocotools COCOeval with crowded-scene maxDets=[1, 10, 300] across all 6 SHEL5K classes."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    coco_gt = COCO(str(gt_json_path))
    if isinstance(predictions, (str, Path)):
        with open(predictions, "r", encoding="utf-8") as f:
            pred_list = json.load(f)
    else:
        pred_list = predictions

    if len(pred_list) == 0:
        empty = {"mAP_50_95": 0.0, "mAP_50": 0.0, "AP_small": 0.0}
        for cname in COCO_ID_TO_NAME.values():
            empty[f"AP_{cname}"] = 0.0
        return empty

    coco_dt = coco_gt.loadRes(pred_list)
    coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
    coco_eval.params.maxDets = list(max_dets)
    if image_ids is not None:
        coco_eval.params.imgIds = list(image_ids)

    if verbose:
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
    else:
        import contextlib
        import io

        with contextlib.redirect_stdout(io.StringIO()):
            coco_eval.evaluate()
            coco_eval.accumulate()
            coco_eval.summarize()

    stats = coco_eval.stats
    results: Dict[str, float] = {
        "mAP_50_95": float(stats[0]),
        "mAP_50": float(stats[1]),
        "AP_small": float(stats[3]),
    }

    precisions = coco_eval.eval["precision"]
    for idx, cat_id in enumerate(coco_eval.params.catIds):
        cat_name = COCO_ID_TO_NAME.get(cat_id, f"cat_{cat_id}")
        p = precisions[:, :, idx, 0, -1]
        valid = p[p > -1]
        results[f"AP_{cat_name}"] = float(np.mean(valid)) if valid.size else 0.0

    return results


# ---------------------------------------------------------------------------
# Class-Aware P/R/F1 & Diagnostic (K+1)x(K+1) Confusion Matrix (IoU >= 0.50)
# ---------------------------------------------------------------------------
def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Pairwise IoU matrix between two [N, 4] and [M, 4] xyxy arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    xa1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    ya1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    xa2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    ya2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, xa2 - xa1) * np.maximum(0.0, ya2 - ya1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(
        0.0, boxes_a[:, 3] - boxes_a[:, 1]
    )
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(
        0.0, boxes_b[:, 3] - boxes_b[:, 1]
    )
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def index_coco_gt_and_preds(
    gt_json_path: Path | str,
    predictions: List[Dict[str, Any]],
) -> Tuple[List[int], Dict[int, List[Tuple[List[float], int]]], Dict[int, List[Tuple[List[float], int, float]]]]:
    """Index ground truth and predictions by image_id as xyxy boxes."""
    with open(gt_json_path, "r", encoding="utf-8") as f:
        gt_data = json.load(f)

    img_ids = [int(img["id"]) for img in gt_data["images"]]
    gt_by_img: Dict[int, List[Tuple[List[float], int]]] = {i: [] for i in img_ids}
    for ann in gt_data["annotations"]:
        gt_by_img[int(ann["image_id"])].append(
            (coco_xywh_to_xyxy(ann["bbox"]), int(ann["category_id"]))
        )

    preds_by_img: Dict[int, List[Tuple[List[float], int, float]]] = {i: [] for i in img_ids}
    for p in predictions:
        iid = int(p["image_id"])
        if iid in preds_by_img:
            preds_by_img[iid].append(
                (coco_xywh_to_xyxy(p["bbox"]), int(p["category_id"]), float(p["score"]))
            )
    return img_ids, gt_by_img, preds_by_img


def evaluate_prf1_and_cm(
    img_ids: Sequence[int],
    gt_by_img: Dict[int, List[Tuple[List[float], int]]],
    preds_by_img: Dict[int, List[Tuple[List[float], int, float]]],
    conf_thresh: float,
    iou_thresh: float = 0.50,
) -> Dict[str, Any]:
    """Compute class-aware 1-to-1 P/R/F1, 6-class macro-F1, and diagnostic 7x7 confusion matrix."""
    tp = {cid: 0 for cid in COCO_CLASS_IDS}
    fp = {cid: 0 for cid in COCO_CLASS_IDS}
    fn = {cid: 0 for cid in COCO_CLASS_IDS}

    # Diagnostic 7x7 matrix: rows = [6 classes, BG/FA], cols = [6 classes, BG/Missed]
    cm = np.zeros((NUM_CLASSES + 1, NUM_CLASSES + 1), dtype=np.int64)
    bg_idx = NUM_CLASSES

    for iid in img_ids:
        gts = gt_by_img.get(iid, [])
        preds = [p for p in preds_by_img.get(iid, []) if p[2] >= conf_thresh]
        preds.sort(key=lambda x: x[2], reverse=True)

        # 1) Class-aware greedy 1-to-1 matching at IoU >= iou_thresh
        for cid in COCO_CLASS_IDS:
            gt_c = np.array([b for b, c in gts if c == cid], dtype=np.float32).reshape(-1, 4)
            pr_c = np.array([b for b, c, _ in preds if c == cid], dtype=np.float32).reshape(-1, 4)
            matched_gt = set()
            if len(pr_c) and len(gt_c):
                ious = compute_iou_matrix(pr_c, gt_c)
                for pi in range(len(pr_c)):
                    best_gi = -1
                    best_iou = iou_thresh - 1e-12
                    for gi in range(len(gt_c)):
                        if gi not in matched_gt and ious[pi, gi] >= best_iou:
                            best_iou = ious[pi, gi]
                            best_gi = gi
                    if best_gi >= 0:
                        matched_gt.add(best_gi)
                        tp[cid] += 1
                    else:
                        fp[cid] += 1
                fn[cid] += len(gt_c) - len(matched_gt)
            else:
                fp[cid] += len(pr_c)
                fn[cid] += len(gt_c)

        # 2) Diagnostic class-agnostic matching for 7x7 confusion matrix
        gt_boxes = np.array([b for b, _ in gts], dtype=np.float32).reshape(-1, 4)
        gt_cls = [c for _, c in gts]
        pr_boxes = np.array([b for b, _, _ in preds], dtype=np.float32).reshape(-1, 4)
        pr_cls = [c for _, c, _ in preds]

        matched_gt_diag = set()
        if len(pr_boxes) and len(gt_boxes):
            ious = compute_iou_matrix(pr_boxes, gt_boxes)
            for pi in range(len(pr_boxes)):
                best_gi = -1
                best_iou = iou_thresh - 1e-12
                for gi in range(len(gt_boxes)):
                    if gi not in matched_gt_diag and ious[pi, gi] >= best_iou:
                        best_iou = ious[pi, gi]
                        best_gi = gi
                if best_gi >= 0:
                    matched_gt_diag.add(best_gi)
                    cm[gt_cls[best_gi] - 1, pr_cls[pi] - 1] += 1
                else:
                    cm[bg_idx, pr_cls[pi] - 1] += 1
        else:
            for pc in pr_cls:
                cm[bg_idx, pc - 1] += 1

        for gi in range(len(gt_boxes)):
            if gi not in matched_gt_diag:
                cm[gt_cls[gi] - 1, bg_idx] += 1

    metrics: Dict[str, Any] = {"conf_thresh": float(conf_thresh), "confusion_matrix": cm}
    f1s = []
    for cid, name in COCO_ID_TO_NAME.items():
        p = tp[cid] / (tp[cid] + fp[cid]) if (tp[cid] + fp[cid]) > 0 else 0.0
        r = tp[cid] / (tp[cid] + fn[cid]) if (tp[cid] + fn[cid]) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        metrics[f"precision_{name}"] = float(p)
        metrics[f"recall_{name}"] = float(r)
        metrics[f"f1_{name}"] = float(f1)
        f1s.append(f1)
    metrics["macro_f1"] = float(np.mean(f1s))
    return metrics


def sweep_validation_threshold(
    img_ids: Sequence[int],
    gt_by_img: Dict[int, List[Tuple[List[float], int]]],
    preds_by_img: Dict[int, List[Tuple[List[float], int, float]]],
    iou_thresh: float = 0.50,
    step: float = 0.005,
) -> Tuple[float, Dict[str, Any]]:
    """Select global confidence threshold maximizing 6-class validation macro-F1 (ties -> higher)."""
    best_thresh = step
    best_f1 = -1.0
    best_metrics: Dict[str, Any] = {}

    thresholds = np.round(np.arange(step, 1.0, step), 4)
    for t in thresholds:
        m = evaluate_prf1_and_cm(img_ids, gt_by_img, preds_by_img, float(t), iou_thresh=iou_thresh)
        if m["macro_f1"] >= best_f1:
            best_f1 = m["macro_f1"]
            best_thresh = float(t)
            best_metrics = m
    return best_thresh, best_metrics


def paired_image_bootstrap(
    gt_json_path: Path | str,
    model_preds: Dict[str, List[Dict[str, Any]]],
    model_thresholds: Dict[str, float],
    n_resamples: int = 1000,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Paired image-level bootstrap (95% CIs) for mAP@50-95, safety-critical recalls, and pairwise AP diffs."""
    rng = np.random.default_rng(seed)
    with open(gt_json_path, "r", encoding="utf-8") as f:
        gt_data = json.load(f)
    all_img_ids = np.array([int(img["id"]) for img in gt_data["images"]])

    indexed = {
        name: index_coco_gt_and_preds(gt_json_path, preds)
        for name, preds in model_preds.items()
    }

    map_samples: Dict[str, List[float]] = {k: [] for k in model_preds}
    head_rec_samples: Dict[str, List[float]] = {k: [] for k in model_preds}
    person_no_rec_samples: Dict[str, List[float]] = {k: [] for k in model_preds}

    for _ in range(n_resamples):
        sampled_ids = rng.choice(all_img_ids, size=len(all_img_ids), replace=True).tolist()
        for name, preds in model_preds.items():
            coco_m = run_coco_eval(gt_json_path, preds, image_ids=sampled_ids)
            map_samples[name].append(coco_m["mAP_50_95"])
            _, gt_by_img, pr_by_img = indexed[name]
            prf = evaluate_prf1_and_cm(
                sampled_ids, gt_by_img, pr_by_img, conf_thresh=model_thresholds[name]
            )
            head_rec_samples[name].append(prf["recall_head"])
            person_no_rec_samples[name].append(prf["recall_person_without_helmet"])

    summary: Dict[str, Any] = {"models": {}, "pairwise_mAP_diff": {}}
    names = list(model_preds.keys())
    for name in names:
        m_arr = np.array(map_samples[name])
        h_arr = np.array(head_rec_samples[name])
        p_arr = np.array(person_no_rec_samples[name])
        summary["models"][name] = {
            "mAP_50_95_ci95": (float(np.percentile(m_arr, 2.5)), float(np.percentile(m_arr, 97.5))),
            "head_recall_ci95": (float(np.percentile(h_arr, 2.5)), float(np.percentile(h_arr, 97.5))),
            "person_without_helmet_recall_ci95": (
                float(np.percentile(p_arr, 2.5)),
                float(np.percentile(p_arr, 97.5)),
            ),
        }

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            diff = np.array(map_samples[a]) - np.array(map_samples[b])
            summary["pairwise_mAP_diff"][f"{a} - {b}"] = {
                "mean_diff": float(np.mean(diff)),
                "ci95": (float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))),
            }
    return summary


# ---------------------------------------------------------------------------
# Synchronized CUDA Latency & Memory Profiler
# ---------------------------------------------------------------------------
def profile_cuda_latency(
    model_fn,
    sample_input,
    n_warmup: int = 50,
    n_runs: int = 300,
) -> Dict[str, float]:
    """Measure synchronized CUDA latency (median, IQR in ms), FPS, and peak GPU memory (GB)."""
    import torch

    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    for _ in range(n_warmup):
        _ = model_fn(sample_input)
    if use_cuda:
        torch.cuda.synchronize()

    timings_ms: List[float] = []
    for _ in range(n_runs):
        if use_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model_fn(sample_input)
        if use_cuda:
            torch.cuda.synchronize()
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(timings_ms)
    median_ms = float(np.median(arr))
    iqr_ms = float(np.percentile(arr, 75) - np.percentile(arr, 25))
    peak_gb = (
        float(torch.cuda.max_memory_allocated() / (1024**3)) if use_cuda else 0.0
    )
    return {
        "median_ms": median_ms,
        "iqr_ms": iqr_ms,
        "fps": 1000.0 / median_ms if median_ms > 0 else 0.0,
        "peak_gpu_mem_gb": peak_gb,
    }
