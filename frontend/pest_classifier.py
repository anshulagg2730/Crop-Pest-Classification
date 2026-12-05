
import streamlit as st
import numpy as np
from PIL import Image
from datetime import datetime
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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
        "image_size": "Image Size",
        "welcome": "Smart Crop Pest Classification System",
        "description": "An intelligent machine learning application for agricultural pest detection.",
        "project_dashboard": "Project Dashboard",
        "get_started": "Get Started",
        "start": "Start Pest Classification",
        "start_info": "Upload a crop pest image and let AI predict its category.",
        "analyze": "Analyze Your Crop Image",
        "upload": "Upload a crop pest image",
        "upload_help": "Select a clear image of the pest.",
        "predict": "Predict Pest",
        "prediction": "Prediction Result",
        "success": "Predicted Pest Category",
        "history_title": "Prediction History",
        "no_history": "No predictions yet. Upload an image to get started.",
        "clear": "Clear History",
        "about_title": "About CropGuard AI",
        "about_text": "CropGuard AI is a machine learning based agricultural pest classification system. It uses HSV colour histogram, HOG and LBP features with a Random Forest classifier.",
        "how": "How It Works",
        "step1": "Upload a crop pest image.",
        "step2": "Extract HSV, HOG and LBP features.",
        "step3": "Random Forest classifies the image.",
        "step4": "View the predicted category.",
        "preview": "Uploaded Image",
        "invalid": "Please upload a valid JPG or PNG image.",
        "error": "Prediction failed",
        "language": "Language",
        "footer": "Smart CropGuard AI | Machine Learning Based Pest Detection"
    },
    "Hindi": {
        "tagline": "बुद्धिमान कृषि कीट पहचान प्रणाली",
        "navigation": "नेविगेशन",
        "dashboard": "डैशबोर्ड",
        "classification": "कीट वर्गीकरण",
        "history": "पिछले परिणाम",
        "about": "प्रोजेक्ट के बारे में",
        "model": "मॉडल की जानकारी",
        "algorithm": "एल्गोरिदम",
        "trees": "डिसीजन ट्री",
        "features": "फीचर्स",
        "image_size": "इमेज साइज",
        "welcome": "स्मार्ट फसल कीट वर्गीकरण प्रणाली",
        "description": "कृषि कीटों की पहचान के लिए मशीन लर्निंग एप्लिकेशन।",
        "project_dashboard": "प्रोजेक्ट डैशबोर्ड",
        "get_started": "शुरू करें",
        "start": "कीट वर्गीकरण शुरू करें",
        "start_info": "फसल के कीट की फोटो अपलोड करें और AI से पहचान करवाएं।",
        "analyze": "फसल की तस्वीर का विश्लेषण करें",
        "upload": "कीट की तस्वीर अपलोड करें",
        "upload_help": "कीट की साफ तस्वीर चुनें।",
        "predict": "कीट की पहचान करें",
        "prediction": "पहचान का परिणाम",
        "success": "पहचानी गई कीट श्रेणी",
        "history_title": "पहले के परिणाम",
        "no_history": "अभी कोई परिणाम नहीं है।",
        "clear": "इतिहास हटाएं",
        "about_title": "CropGuard AI के बारे में",
        "about_text": "CropGuard AI एक मशीन लर्निंग आधारित कृषि कीट वर्गीकरण प्रणाली है। यह HSV कलर हिस्टोग्राम, HOG और LBP फीचर्स के साथ Random Forest classifier का उपयोग करती है।",
        "how": "यह कैसे काम करता है",
        "step1": "कीट की तस्वीर अपलोड करें।",
        "step2": "HSV, HOG और LBP फीचर्स निकाले जाते हैं।",
        "step3": "Random Forest तस्वीर का वर्गीकरण करता है।",
        "step4": "पहचानी गई श्रेणी देखें।",
        "preview": "अपलोड की गई तस्वीर",
        "invalid": "कृपया JPG या PNG तस्वीर अपलोड करें।",
        "error": "पहचान में समस्या",
        "language": "भाषा",
        "footer": "Smart CropGuard AI | मशीन लर्निंग आधारित कीट पहचान"
    }
}

t = TEXT[st.session_state.language]

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background: #f3f8f5;
    color: #183b2d;
}

[data-testid="stSidebar"] {
    background: #0c3025;
}

[data-testid="stSidebar"] * {
    color: #f4fff8;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background: transparent;
    border-radius: 9px;
    padding: 7px 9px;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: #185b43;
}

.hero {
    background: linear-gradient(115deg, #07513b, #16805c);
    color: white;
    padding: 42px;
    border-radius: 20px;
    margin-bottom: 30px;
    box-shadow: 0 8px 24px rgba(0,60,40,.12);
}

.hero h1 {
    color: white;
    font-size: 39px;
    margin-bottom: 14px;
}

.hero p {
    color: #e5f5ec;
    font-size: 16px;
}

.metric-card {
    background: white;
    border: 1px solid #e1ebe5;
    border-radius: 16px;
    padding: 24px;
    min-height: 112px;
    box-shadow: 0 4px 14px rgba(0,50,30,.04);
}

.metric-label {
    color: #7b8c83;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
}

.metric-value {
    color: #14583f;
    font-size: 22px;
    font-weight: 750;
    margin-top: 10px;
}

.info-card {
    background: white;
    border: 1px solid #e2ebe5;
    border-radius: 15px;
    padding: 23px;
    margin-bottom: 15px;
}

.stButton > button {
    background: #117653;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 11px 22px;
    font-weight: 600;
}

.stButton > button:hover {
    background: #07583d;
    color: white;
    border: none;
}

h1, h2, h3 {
    color: #164b37;
}

[data-testid="stFileUploader"] {
    background: white;
    border: 1px solid #dce8df;
    border-radius: 14px;
    padding: 15px;
}

.footer {
    text-align: center;
    color: #83948a;
    font-size: 12px;
    padding: 25px 0 10px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------

with st.sidebar:
    st.markdown("## 🌿 CropGuard AI")
    st.markdown(
        f"<div style='font-size:16px;font-weight:600;margin-top:8px'>{t['tagline']}</div>",
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)

    st.caption("🌐 " + t["language"])

    language = st.selectbox(
        "Language",
        ["English", "Hindi"],
        index=["English", "Hindi"].index(st.session_state.language),
        label_visibility="collapsed"
    )

    if language != st.session_state.language:
        st.session_state.language = language
        st.rerun()

    st.markdown("---")
    st.markdown("### 🧭 " + t["navigation"])

    pages = [
        t["dashboard"],
        t["classification"],
        t["history"],
        t["about"]
    ]

    page_map = {
        t["dashboard"]: "Dashboard",
        t["classification"]: "Pest Classification",
        t["history"]: "Prediction History",
        t["about"]: "About Project"
    }

    current_label = next(
        (label for label, page in page_map.items()
         if page == st.session_state.page),
        t["dashboard"]
    )

    selected = st.radio(
        "Navigation",
        pages,
        index=pages.index(current_label),
        label_visibility="collapsed"
    )

    st.session_state.page = page_map[selected]

    st.markdown("---")
    st.markdown("### ⚙️ " + t["model"])
    st.markdown(f"**{t['algorithm']}:** Random Forest")
    st.markdown(f"**{t['trees']}:** 100")
    st.markdown(f"**{t['features']}:** HSV + HOG + LBP")
    st.markdown(f"**{t['image_size']}:** 128 × 128")

# ---------------- HERO ----------------

st.markdown(f"""
<div class="hero">
    <h1>🌿 CropGuard AI</h1>
    <b>{t['welcome']}</b>
    <p>{t['description']}</p>
</div>
""", unsafe_allow_html=True)

# ---------------- DASHBOARD ----------------

if st.session_state.page == "Dashboard":

    st.header("📊 " + t["project_dashboard"])

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">AI ALGORITHM</div>
            <div class="metric-value">Random Forest</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">DECISION TREES</div>
            <div class="metric-value">100 Trees</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">FEATURE EXTRACTION</div>
            <div class="metric-value">HSV + HOG + LBP</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.header("🚀 " + t["get_started"])

    st.markdown(
        f"<div class='info-card'>{t['start_info']}</div>",
        unsafe_allow_html=True
    )

    if st.button("🚀 " + t["start"], key="start_classification"):
        st.session_state.page = "Pest Classification"
        st.rerun()

# ---------------- CLASSIFICATION ----------------

elif st.session_state.page == "Pest Classification":

    st.header("🔬 " + t["analyze"])

    st.write(t["upload_help"])

    uploaded_file = st.file_uploader(
        t["upload"],
        type=["jpg", "jpeg", "png"],
        key="pest_image"
    )

    if uploaded_file is not None:

        try:
            image = Image.open(uploaded_file).convert("RGB")

            left, right = st.columns([1, 1])

            with left:
                st.image(
                    image,
                    caption=t["preview"],
                    use_container_width=True
                )

            with right:
                st.markdown("### 📌 " + t["how"])
                st.markdown("**01. Upload** — " + t["step1"])
                st.markdown("**02. Extract** — " + t["step2"])
                st.markdown("**03. Predict** — " + t["step3"])
                st.markdown("**04. Result** — " + t["step4"])

            st.markdown("---")

            if st.button("🔍 " + t["predict"], key="predict_button"):

                with st.spinner("Analyzing image..."):
                    try:
                        prediction = predict_pest(np.array(image))

                        st.success(
                            f"### {t['success']}: {prediction}"
                        )

                        st.session_state.history.insert(0, {
                            "time": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
                            "prediction": str(prediction),
                            "filename": uploaded_file.name
                        })

                    except Exception as e:
                        st.error(f"{t['error']}: {e}")

        except Exception:
            st.error(t["invalid"])

# ---------------- HISTORY ----------------

elif st.session_state.page == "Prediction History":

    st.header("📜 " + t["history_title"])

    if st.session_state.history:

        if st.button("🗑️ " + t["clear"]):
            st.session_state.history = []
            st.rerun()

        for i, item in enumerate(st.session_state.history):
            st.markdown(f"""
            <div class="info-card">
                <b>Prediction {i + 1}</b><br><br>
                📷 {item['filename']}<br>
                🐛 Predicted Category: <b>{item['prediction']}</b><br>
                🕒 {item['time']}
            </div>
            """, unsafe_allow_html=True)

    else:
        st.info(t["no_history"])

# ---------------- ABOUT ----------------

elif st.session_state.page == "About Project":

    st.header("ℹ️ " + t["about_title"])

    st.markdown(
        f"<div class='info-card'>{t['about_text']}</div>",
        unsafe_allow_html=True
    )

    st.header("⚙️ " + t["how"])

    for i, step in enumerate([
        t["step1"], t["step2"], t["step3"], t["step4"]
    ], 1):
        st.markdown(
            f"<div class='info-card'><b>Step {i}:</b> {step}</div>",
            unsafe_allow_html=True
        )

    st.header("🧠 Model Details")

    st.markdown("""
    <div class="info-card">
        <b>Algorithm:</b> Random Forest<br><br>
        <b>Feature Extraction:</b> HSV Colour Histogram, HOG, LBP<br><br>
        <b>Image Size:</b> 128 × 128<br><br>
        <b>Prediction:</b> Image-based pest category classification
    </div>
    """, unsafe_allow_html=True)

# ---------------- FOOTER ----------------

st.markdown(
    f"<div class='footer'>🌿 {t['footer']}</div>",
    unsafe_allow_html=True
)
