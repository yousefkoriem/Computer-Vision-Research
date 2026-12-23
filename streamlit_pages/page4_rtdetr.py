"""Page 4: RT-DETR-L (Model & Training + Live Inference)."""

from src.st_inference import render_model_page

render_model_page(
    model_key="rtdetr",
    architecture_summary="""
    - **Architecture:** Ultralytics **RT-DETR-L** (HGNetv2-L CNN backbone + hybrid encoder with AIFI intra-scale attention and CCFM cross-scale fusion + IoU-aware query selection + 300-query Transformer decoder).
    - **Initialization:** Fine-tuned from official COCO-pretrained `rtdetr-l.pt` (32.81M parameters, 54.80 `fvcore` GFLOPs).
    - **Post-Processing:** End-to-end set prediction — **NMS-free** (300 object queries).
    - **Training Schedule:** AdamW (`lr0=1e-4`, `wd=1e-4`, `batch=16` on 2×T4), **full FP32 precision (`amp=False`)** and `deterministic=False` on CUDA. Best checkpoint selected at **epoch 9**, early-stopped at **epoch 29** (3.37 h total).
    """,
    extra_notes="Highest detection accuracy across every metric: 0.6335 mAP@50–95, 0.9145 mAP@50, 0.5448 AP_small, and 88.46% unhelmeted-head recall (60% fewer missed unprotected heads than RetinaNet).",
)
