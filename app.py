"""Head-Level Safety Helmet Detection — 6-Page Streamlit Research Dashboard.

Run locally with:
    .venv\\Scripts\\streamlit.exe run app.py
"""

import streamlit as st

st.set_page_config(
    page_title="Safety Helmet Detection — IEEE Research Dashboard",
    page_icon="⛑️",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = [
    st.Page("streamlit_pages/page1_preprocessing.py", title="1. Preprocessing & Dataset", icon="🧹", default=True),
    st.Page("streamlit_pages/page2_retinanet.py", title="2. RetinaNet-R50-FPN", icon="🧱"),
    st.Page("streamlit_pages/page3_yolo11.py", title="3. YOLO11s", icon="⚡"),
    st.Page("streamlit_pages/page4_rtdetr.py", title="4. RT-DETR-L", icon="🎯"),
    st.Page("streamlit_pages/page5_evaluation.py", title="5. Evaluation & Comparison", icon="📊"),
    st.Page("streamlit_pages/page6_about.py", title="6. About Us", icon="👥"),
]

with st.sidebar:
    st.markdown("### ⛑️ Safety Helmet Detection")
    st.caption("Head-Level PPE Compliance on SHEL5K\nFCAI — Beni-Suef University")
    st.divider()

nav = st.navigation(pages)
nav.run()
