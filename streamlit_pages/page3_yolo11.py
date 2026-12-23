"""Page 3: YOLO11s (Model & Training + Live Inference)."""

from src.st_inference import render_model_page

render_model_page(
    model_key="yolo11",
    architecture_summary="""
    - **Architecture:** Ultralytics **YOLO11s** (C3k2 blocks + SPPF + C2PSA spatial attention + PAN neck + anchor-free decoupled P3/P4/P5 head with Distribution Focal Loss).
    - **Initialization:** Fine-tuned from official COCO-pretrained `yolo11s.pt` (9.43M parameters, 10.78 `fvcore` GFLOPs).
    - **Post-Processing:** Class-wise NMS (`iou=0.7`, `agnostic_nms=False`, `max_det=300`).
    - **Training Schedule:** SGD (`lr0=0.01`, `batch=32` on 2×T4, AMP on), harmonized modest augmentations only. Best checkpoint selected at **epoch 38**, early-stopped at **epoch 58** (0.42 h total).
    """,
    extra_notes="Fastest and most lightweight detector in the benchmark: 74.2 FPS on Tesla T4 (3.66× faster than RT-DETR-L, 4.34× faster than RetinaNet-R50-FPN) with strong 0.5908 mAP@50–95.",
)
