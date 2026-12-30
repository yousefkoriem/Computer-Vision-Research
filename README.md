# Head-Level Safety Helmet Detection (IEEE Research Benchmark)

<p align="left">
  <a href="https://computer-vision-research-g3-wed.streamlit.app/"><img src="https://img.shields.io/badge/Live_Dashboard-Streamlit-ff4b4b?style=for-the-badge&logo=streamlit&logoColor=white" alt="Live Streamlit Dashboard" /></a>
  <a href="https://yousefkoriem.github.io/Computer-Vision-Research/"><img src="https://img.shields.io/badge/Project_Pages-GitHub_Pages-222222?style=for-the-badge&logo=githubpages&logoColor=38bdf8" alt="GitHub Pages" /></a>
  <a href="paper/ieee_compsoc_helmet_detection.pdf"><img src="https://img.shields.io/badge/Paper-IEEE_PDF-00629b?style=for-the-badge&logo=ieee&logoColor=white" alt="IEEE Paper PDF" /></a>
  <img src="https://img.shields.io/badge/PyTorch-2.x-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/YOLO11_%7C_RT--DETR-Ultralytics-00ffff?style=for-the-badge&logoColor=black" alt="Ultralytics" />
  <a href="https://github.com/yousefkoriem/Computer-Vision-Research/blob/master/LICENSE"><img src="https://img.shields.io/badge/License-MIT-22c55e?style=for-the-badge" alt="MIT License" /></a>
</p>

A practical, head-level **Personal Protective Equipment (PPE)** compliance object detection benchmark on the **SHEL5K** construction safety dataset, comparing **RetinaNet-R50-FPN**, **YOLO11s**, and **RT-DETR-L**—complete with a compiled **IEEE Computer Society paper** and an interactive **6-page Streamlit research dashboard**.

---

## Key Highlights

- **Single-Stage Head-Level Formulation:** Directly localizes and classifies visible heads as `helmeted_head` or `unhelmeted_head` in a single pass, eliminating brittle worker-to-helmet association heuristics.
- **Controlled Benchmark on SHEL5K:** 5,000 construction-site images (`16,048` `helmeted_head` and `6,120` `unhelmeted_head` bounding boxes), 640×640 aspect-ratio-preserving letterboxing, validation-tuned confidence thresholds, and held-out test evaluation.
- **Best Accuracy (`RT-DETR-L`):** **0.6335 mAP@50–95**, **0.9145 mAP@50**, **88.46%** unhelmeted-head recall, and **0.8863 macro-F1** at **20.3 FPS** (Tesla T4, NMS-free).
- **Best Speed–Efficiency Trade-off (`YOLO11s`):** **74.2 FPS** with only **9.43M** parameters and **10.78 GFLOPs** while maintaining **0.5908 mAP@50–95** and **84.97%** unhelmeted-head recall.

---

## Final Held-Out Test Results

### Detection Accuracy

| Model | Threshold | mAP@50–95 | mAP@50 | AP (Small) | Helmeted F1 | Unhelmeted Recall | Unhelmeted F1 | Macro-F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **RetinaNet-R50-FPN** *(random init.)* | 0.478 | 0.5208 | 0.8054 | 0.4291 | 0.7943 | 71.14% | 0.7771 | 0.7857 |
| **YOLO11s** *(COCO pretrained)* | 0.356 | 0.5908 | 0.8787 | 0.5033 | 0.8616 | 84.97% | 0.8401 | 0.8508 |
| **RT-DETR-L** *(COCO pretrained, NMS-free)* | 0.620 | **0.6335** | **0.9145** | **0.5448** | **0.8779** | **88.46%** | **0.8948** | **0.8863** |

### Efficiency & Runtime (Tesla T4, 200 timed images, 50 warmups)

| Model | Parameters | Weights (MB) | GFLOPs (`fvcore`) | Median Latency (ms) | FPS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RetinaNet-R50-FPN** | 32.24M | 123.3 | 81.51 | 58.48 | 17.1 |
| **YOLO11s** | **9.43M** | **36.2** | **10.78** | **13.47** | **74.2** |
| **RT-DETR-L** | 32.81M | 125.7 | 54.80 | 49.28 | 20.3 |

### Comparison Figures

![Test Metrics and Pareto Frontier](artifacts/figures/05_comparison/test_metrics_and_pareto.png)

![Per-Class Precision, Recall, and F1 Comparison](artifacts/figures/05_comparison/per_class_prf1_comparison.png)

---

## Interactive 6-Page Streamlit Dashboard

Launch the live dashboard at **[computer-vision-research-g3-wed.streamlit.app](https://computer-vision-research-g3-wed.streamlit.app/)**:

1. **Preprocessing & Dataset:** Interactive 640×640 letterboxing preview and SHEL5K dataset overview.
2. **RetinaNet-R50-FPN:** Architecture summary, training curves, and live image inference.
3. **YOLO11s:** Architecture summary, validation curves, and live image inference.
4. **RT-DETR-L:** Architecture summary, validation curves, and live image inference.
5. **Evaluation & Comparison:** Held-out test metrics, Pareto trade-off plots, per-class P/R/F1, and runtime benchmarks.
6. **About Us:** Research team, affiliation, evaluation metadata, and downloadable IEEE paper PDF.

---

## Repository Structure

```text
Computer-Vision-Research/
├── app.py                        # Streamlit 6-page dashboard entrypoint
├── streamlit_pages/              # Pages 1–6 (preprocessing, models, evaluation, about)
├── src/
│   ├── helmet_utils.py           # Shared dataset/evaluation utilities
│   ├── generate_figures.py       # Benchmark visualization builder
│   └── st_inference.py           # Cached model loading, letterboxing & inference
├── notebooks/                    # 01–05 training, QC & evaluation notebooks
├── artifacts/
│   ├── evaluation/               # metrics.csv, runtime.csv, thresholds & predictions
│   ├── figures/                  # Training, validation & final comparison figures
│   └── saved_models/             # Trained weights (Git LFS)
├── paper/                        # IEEE Computer Society LaTeX source & compiled PDF
├── packages.txt                  # System libs (libgl1, libglib2.0-0) for Streamlit Cloud
├── pyproject.toml                # uv dependency specification
└── requirements.txt              # pip / Streamlit Cloud dependencies
```

---

## Running Locally

```bash
# Clone with Git LFS weights
git clone https://github.com/yousefkoriem/Computer-Vision-Research.git
cd Computer-Vision-Research
git lfs pull

# Install dependencies (uv recommended)
uv sync
# Or with pip:
pip install -r requirements.txt

# Launch the Streamlit dashboard
streamlit run app.py
```

---

## Research Team (FCAI — Beni-Suef University)

| Name | Student ID |
| :--- | :---: |
| **Yousef Khaled** | `230399` |
| **Ahmed Maher** | `230429` |
| **Yousef Rady** | `230400` |
| **Farah Ahmed** | `230238` |
| **Hajer Fathi** | `230423` |

## License

This project is licensed under the [MIT License](https://github.com/yousefkoriem/Computer-Vision-Research/blob/master/LICENSE).
