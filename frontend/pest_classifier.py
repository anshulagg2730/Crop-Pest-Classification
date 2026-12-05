
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
import numpy as np
from PIL import Image
from backend.predictor import predict_pest

st.set_page_config(
    page_title="CropGuard AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- SESSION STATE ----------------

if "page" not in st.session_state:
    st.session_state.page = "Dashboard"

if "language" not in st.session_state:
    st.session_state.language = "English"

if "history" not in st.session_state:
    st.session_state.history = []

# ---------------- TRANSLATIONS ----------------

TEXT = {
    "English": {
        "tagline": "Intelligent Agricultural Pest Detection",
        "navigation": "Navigation",
        "dashboard": "Dashboard",
        "classification": "Pest Classification",
        "history": "Prediction History",
        "about": "About Project",
        "model": "Model Information",
        "algorithm": "Algorithm",
        "trees": "Decision Trees",
        "features": "Features",
        "size": "Image Size",
        "welcome": "Smart Crop Pest Classification System",
        "description": "An intelligent machine learning application for agricultural pest detection.",
        "dashboard_title": "Project Dashboard",
        "get_started": "Get Started",
        "start": "🚀 Start Pest Classification",
        "start_text": "Upload a crop pest image and let AI predict its category.",
        "upload_title": "Analyze Your Crop Image",
        "upload": "Upload a crop pest image",
        "predict": "🔍 Predict Pest",
        "clear": "Clear Image",
        "result": "Prediction Result",
        "history_title": "Prediction History",
        "no_history": "No predictions yet. Upload an image to get started.",
        "about_title": "About CropGuard AI",
        "about_text": "CropGuard AI is a machine learning based agricultural pest classification system. It uses HSV colour histogram, HOG and LBP features with a Random Forest classifier.",
        "how": "How It Works",
        "step1": "Upload a crop pest image.",
        "step2": "Extract HSV, HOG and LBP features.",
        "step3": "Random Forest predicts the pest category.",
        "step4": "View your prediction result.",
        "language": "🌐 Language",
        "hint": "For better results, upload a clear and focused pest image."
    },
    "Hindi": {
        "tagline": "कृषि कीटों की बुद्धिमान पहचान",
        "navigation": "नेविगेशन",
        "dashboard": "डैशबोर्ड",
        "classification": "कीट पहचान",
        "history": "पिछले परिणाम",
        "about": "प्रोजेक्ट के बारे में",
        "model": "मॉडल की जानकारी",
        "algorithm": "एल्गोरिदम",
        "trees": "डिसीजन ट्री",
        "features": "फीचर्स",
        "size": "इमेज साइज",
        "welcome": "स्मार्ट फसल कीट वर्गीकरण सिस्टम",
        "description": "कृषि कीटों की पहचान करने वाला मशीन लर्निंग एप्लिकेशन।",
        "dashboard_title": "प्रोजेक्ट डैशबोर्ड",
        "get_started": "शुरू करें",
        "start": "🚀 कीट पहचान शुरू करें",
        "start_text": "फसल के कीट की फोटो अपलोड करें और AI से पहचान करवाएं।",
        "upload_title": "अपनी फसल की फोटो का विश्लेषण करें",
        "upload": "कीट की फोटो अपलोड करें",
        "predict": "🔍 कीट की पहचान करें",
        "clear": "फोटो हटाएं",
        "result": "पहचान का परिणाम",
        "history_title": "पहचान का इतिहास",
        "no_history": "अभी कोई परिणाम नहीं है। पहचान शुरू करने के लिए फोटो अपलोड करें।",
        "about_title": "CropGuard AI के बारे में",
        "about_text": "CropGuard AI एक मशीन लर्निंग आधारित कृषि कीट वर्गीकरण सिस्टम है। यह Random Forest मॉडल के साथ HSV, HOG और LBP फीचर्स का उपयोग करता है।",
        "how": "यह कैसे काम करता है",
        "step1": "कीट की फोटो अपलोड करें।",
        "step2": "HSV, HOG और LBP फीचर्स निकाले जाते हैं।",
        "step3": "Random Forest कीट की पहचान करता है।",
        "step4": "पहचान का परिणाम देखें।",
        "language": "🌐 भाषा",
        "hint": "बेहतर परिणाम के लिए साफ और स्पष्ट फोटो अपलोड करें।"
    }
}

t = TEXT[st.session_state.language]

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background: #f3f8f5;
}
[data-testid="stSidebar"] {
    background: #0b3025;
}
[data-testid="stSidebar"] * {
    color: #ffffff;
}
.main-title {
    background: linear-gradient(115deg, #07543d, #16845e);
    padding: 38px;
    border-radius: 22px;
    color: white;
    margin-bottom: 28px;
}
.main-title h1 {
    color: white;
    font-size: 42px;
    font-weight: 800;
}
.main-title p {
    color: #e3f4eb;
    font-size: 16px;
}
.metric-card {
    background: white;
    padding: 24px;
    border-radius: 17px;
    border: 1px solid #e3ebe5;
    min-height: 115px;
}
.metric-card small {
    color: #77857d;
    font-weight: bold;
    letter-spacing: 1px;
}
.metric-card h3 {
    color: #145b43;
    margin-top: 12px;
}
.section-title {
    color: #124b38;
    font-size: 25px;
    font-weight: 750;
    margin-top: 25px;
    margin-bottom: 15px;
}
.info-card {
    background: white;
    border: 1px solid #e2ebe5;
    border-radius: 16px;
    padding: 22px;
    margin-bottom: 15px;
}
div.stButton > button {
    background: #147653;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 11px 22px;
    font-weight: 600;
}
div.stButton > button:hover {
    background: #0b573d;
    color: white;
    border: none;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("## 🌿 CropGuard AI")
    st.markdown(
        f"<div style='font-size:16px;color:#d5e7dc;font-weight:600'>{t['tagline']}</div>",
        unsafe_allow_html=True
    )

    st.selectbox(
        t["language"],
        ["English", "Hindi"],
        key="language"
    )

    st.markdown("---")
    st.markdown(f"### 🧭 {t['navigation']}")

    pages = [
        ("🔴", t["dashboard"], "Dashboard"),
        ("🔬", t["classification"], "Pest Classification"),
        ("📊", t["history"], "Prediction History"),
        ("ℹ️", t["about"], "About Project")
    ]

    for icon, label, page in pages:
        if st.button(
            f"{icon}  {label}",
            key=f"nav_{page}",
            use_container_width=True
        ):
            st.session_state.page = page
            st.rerun()

    st.markdown("---")
    st.markdown(f"### ⚙️ {t['model']}")
    st.markdown(f"**{t['algorithm']}:** Random Forest")
    st.markdown(f"**{t['trees']}:** 100")
    st.markdown(f"**{t['features']}:** HSV + HOG + LBP")
    st.markdown(f"**{t['size']}:** 128 × 128")

# ---------------- HEADER ----------------

st.markdown(f"""
<div class="main-title">
    <h1>🌿 CropGuard AI</h1>
    <b>{t['welcome']}</b>
    <p>{t['description']}</p>
</div>
""", unsafe_allow_html=True)

# ---------------- DASHBOARD ----------------

if st.session_state.page == "Dashboard":

    st.markdown(
        f"<div class='section-title'>📊 {t['dashboard_title']}</div>",
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="metric-card">
        <small>AI ALGORITHM</small>
        <h3>Random Forest</h3>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="metric-card">
        <small>DECISION TREES</small>
        <h3>100 Trees</h3>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="metric-card">
        <small>FEATURE EXTRACTION</small>
        <h3>HSV + HOG + LBP</h3>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        f"<div class='section-title'>🚀 {t['get_started']}</div>",
        unsafe_allow_html=True
    )

    st.markdown(
        f"<div class='info-card'>{t['start_text']}</div>",
        unsafe_allow_html=True
    )

    if st.button(t["start"], key="start_classification"):
        st.session_state.page = "Pest Classification"
        st.rerun()

# ---------------- PEST CLASSIFICATION ----------------

elif st.session_state.page == "Pest Classification":

    st.markdown(
        f"<div class='section-title'>🔬 {t['upload_title']}</div>",
        unsafe_allow_html=True
    )

    left, right = st.columns([1.15, 0.85], gap="large")

    with left:

        uploaded_file = st.file_uploader(
            t["upload"],
            type=["jpg", "jpeg", "png"],
            key="pest_image"
        )

        st.caption(t["hint"])

        if uploaded_file is not None:

            if uploaded_file.size > 20 * 1024 * 1024:
                st.error("Image must be below 20 MB.")
            else:
                try:
                    image = Image.open(uploaded_file).convert("RGB")

                    st.image(
                        image,
                        caption="Uploaded Crop Image",
                        use_container_width=True
                    )

                    if st.button(t["predict"], key="predict_button"):

                        with st.spinner("Analyzing image..."):

                            prediction = predict_pest(np.array(image))

                            st.session_state.last_prediction = str(prediction)

                            st.session_state.history.insert(0, {
                                "prediction": str(prediction),
                                "filename": uploaded_file.name
                            })

                        st.success(
                            f"{t['result']}: {prediction}"
                        )

                except Exception as e:
                    st.error(f"Prediction failed: {e}")

    with right:

        st.markdown(
            f"<div class='info-card'><h3>📌 {t['how']}</h3></div>",
            unsafe_allow_html=True
        )

        for i, step in enumerate(
            [t["step1"], t["step2"], t["step3"], t["step4"]],
            1
        ):
            st.markdown(
                f"<div class='info-card'><b>0{i}.</b> {step}</div>",
                unsafe_allow_html=True
            )

# ---------------- PREDICTION HISTORY ----------------

elif st.session_state.page == "Prediction History":

    st.markdown(
        f"<div class='section-title'>📊 {t['history_title']}</div>",
        unsafe_allow_html=True
    )

    if not st.session_state.history:
        st.info(t["no_history"])
    else:
        for item in st.session_state.history:
            st.markdown(
                f"<div class='info-card'>"
                f"<b>Image:</b> {item['filename']}<br>"
                f"<b>Prediction:</b> {item['prediction']}"
                f"</div>",
                unsafe_allow_html=True
            )

        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.rerun()

# ---------------- ABOUT PROJECT ----------------

elif st.session_state.page == "About Project":

    st.markdown(
        f"<div class='section-title'>ℹ️ {t['about_title']}</div>",
        unsafe_allow_html=True
    )

    st.markdown(
        f"<div class='info-card'>{t['about_text']}</div>",
        unsafe_allow_html=True
    )

    st.markdown(f"### {t['how']}")

    for i, step in enumerate(
        [t["step1"], t["step2"], t["step3"], t["step4"]],
        1
    ):
        st.markdown(
            f"<div class='info-card'><b>Step {i}:</b> {step}</div>",
            unsafe_allow_html=True
        )

# ---------------- FOOTER ----------------

st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#819087;font-size:13px'>"
    "🌿 CropGuard AI | Smart Crop Pest Classification System"
    "</div>",
    unsafe_allow_html=True
)
