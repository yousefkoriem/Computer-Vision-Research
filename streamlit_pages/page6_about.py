"""Page 6: About Us — Research Team, Affiliation, and IEEE Paper."""

import pandas as pd
import streamlit as st

from src.st_inference import PAPER_PDF, load_eval_tables

st.title("6. About Us")
st.markdown("### Head-Level Safety Helmet Detection in Construction Environments")
st.markdown(
    "**A Practical Comparison of RetinaNet, YOLO11, and RT-DETR**  \n"
    "*Faculty of Computers and Artificial Intelligence, Beni-Suef University*"
)

st.divider()

st.subheader("Research Team")
team_df = pd.DataFrame(
    [
        {"Name": "Yousef Khaled", "Student ID": "230399"},
        {"Name": "Ahmed Maher", "Student ID": "230429"},
        {"Name": "Yousef Rady", "Student ID": "230400"},
        {"Name": "Farah Ahmed", "Student ID": "230238"},
        {"Name": "Hajer Fathi", "Student ID": "230423"},
    ]
)

cols = st.columns(5)
for col, row in zip(cols, team_df.itertuples()):
    with col:
        st.markdown(
            f"""
            <div style="padding: 1rem; border-radius: 10px; border: 1px solid #d0d7de; text-align: center;">
                <div style="font-size: 1.05rem; font-weight: 700;">{row.Name}</div>
                <div style="color: #57606a; font-size: 0.9rem; margin-top: 4px;">ID: {row._2}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.divider()

col_left, col_right = st.columns([1.3, 1.0])
with col_left:
    st.subheader("Project Overview")
    st.markdown(
        """
        This study investigates single-detector, head-level safety helmet compliance screening on construction sites
        using the **SHEL5K** dataset (5,000 images; 16,048 `helmeted_head` and 6,120 `unhelmeted_head` boxes).
        By directly localizing visible heads and classifying helmet status in one pass, the formulation eliminates
        brittle multi-stage worker-to-helmet association.

        **Key Findings:**
        - **RT-DETR-L (COCO, FP32, NMS-free)** achieved the highest detection quality (**0.6335 mAP@50–95**,
          **0.9145 mAP@50**, **88.46%** unhelmeted-head recall, **0.8863** macro-F1) at **20.3 FPS** on a Tesla T4.
        - **YOLO11s (COCO, AMP)** delivered the strongest speed–efficiency trade-off (**74.2 FPS**, **9.43M** params,
          **10.78 GFLOPs**) while maintaining **0.5908 mAP@50–95** and **84.97%** unhelmeted-head recall.
        - **RetinaNet-R50-FPN (random init.)** reached **0.5208 mAP@50–95** at **17.1 FPS** after 100 epochs,
          illustrating the convergence and accuracy advantages of COCO transfer learning in practical PPE workflows.
        """
    )

with col_right:
    st.subheader("IEEE Computer Society Paper")
    if PAPER_PDF.exists():
        st.success("Compiled IEEE Computer Society PDF is available.")
        st.download_button(
            label="📄 Download IEEE Paper (PDF)",
            data=PAPER_PDF.read_bytes(),
            file_name="ieee_compsoc_helmet_detection.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    else:
        st.warning("Compiled PDF not found at `paper/ieee_compsoc_helmet_detection.pdf`.")

    _, _, _, env_json = load_eval_tables()
    with st.expander("Evaluation Environment Metadata"):
        st.json({k: v for k, v in env_json.items() if k != "dataset_info"})
