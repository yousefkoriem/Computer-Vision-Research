"""Page 2: RetinaNet-R50-FPN (Model & Training + Live Inference)."""

from src.st_inference import render_model_page

render_model_page(
    model_key="retinanet",
    architecture_summary="""
    - **Architecture:** TorchVision `retinanet_resnet50_fpn` (ResNet-50 backbone + FPN levels P3–P7 + dense anchor head + Focal Loss).
    - **Initialization:** Strictly **random initialization** (`weights=None`, `weights_backbone=None`, `num_classes=3`, `trainable_backbone_layers=5`, ordinary `BatchNorm2d`).
    - **Post-Processing:** Class-wise NMS (`nms_thresh=0.7`, `score_thresh=0.001`, `detections_per_img=300`).
    - **Training Schedule:** SGD (`momentum=0.9`, `wd=1e-4`, `grad_clip=10.0`), 5-epoch warmup + cosine decay over 100 epochs (AMP on). Best checkpoint selected via shared `COCOeval` at **epoch 94 / 100**.
    """,
    extra_notes="Note: RetinaNet transitioned mid-run at epoch 67 from Colab 1×T4 (batch 8, lr 0.005) to Kaggle 2×T4 DDP (batch 16, lr 0.01) and was still improving near epoch 100 (potentially under-trained from scratch).",
)
