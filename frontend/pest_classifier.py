
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
import numpy as np
from PIL import Image
from datetime import datetime
from backend.predictor import predict_pest

st.set_page_config(
    page_title="CropGuard AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- SESSION STATE ----------------
if "language" not in st.session_state:
    st.session_state.language = "English"

if "page" not in st.session_state:
    st.session_state.page = "Dashboard"

if "history" not in st.session_state:
    st.session_state.history = []

if "prediction" not in st.session_state:
    st.session_state.prediction = None

# ---------------- LANGUAGE ----------------
EN = {
    "dashboard": "Dashboard",
    "classification": "Pest Classification",
    "history": "Prediction History",
    "about": "About Project",
    "welcome": "Smart Crop Pest Classification System",
    "description": "An intelligent machine learning application for agricultural pest detection.",
    "algorithm": "AI Algorithm",
    "trees": "Decision Trees",
    "features": "Feature Extraction",
    "start": "Start Pest Classification",
    "upload": "Upload Crop Pest Image",
    "predict": "Predict Pest",
    "how": "How It Works",
    "step1": "Upload a clear crop pest image.",
    "step2": "HSV, HOG and LBP features are extracted.",
    "step3": "Random Forest predicts the pest category.",
    "step4": "View your prediction result.",
    "result": "Prediction Result",
    "category": "Predicted Pest Category",
    "confidence": "Prediction Confidence",
    "history_title": "Your Prediction History",
    "no_history": "No predictions yet. Upload an image to get started.",
    "clear": "Clear History",
    "about_title": "About CropGuard AI",
    "about_text": "CropGuard AI is a machine learning based agricultural pest classification system. It uses image processing and a Random Forest classifier to predict pest categories.",
    "model": "Model Information",
    "image_size": "Image Size",
    "language": "Language",
    "upload_hint": "Supported formats: JPG, JPEG, PNG",
    "processing": "Analyzing image...",
    "success": "Prediction completed successfully!",
    "error": "Prediction failed. Please try another image.",
    "home": "Home"
}

HI = {
    "dashboard": "डैशबोर्ड",
    "classification": "कीट वर्गीकरण",
    "history": "पिछले परिणाम",
    "about": "प्रोजेक्ट के बारे में",
    "welcome": "स्मार्ट फसल कीट वर्गीकरण सिस्टम",
    "description": "कृषि कीटों की पहचान के लिए एक स्मार्ट मशीन लर्निंग एप्लिकेशन।",
    "algorithm": "AI एल्गोरिदम",
    "trees": "डिसीजन ट्री",
    "features": "फीचर एक्सट्रैक्शन",
    "start": "कीट वर्गीकरण शुरू करें",
    "upload": "फसल के कीट की फोटो अपलोड करें",
    "predict": "कीट की पहचान करें",
    "how": "यह कैसे काम करता है",
    "step1": "कीट की साफ फोटो अपलोड करें।",
    "step2": "HSV, HOG और LBP फीचर्स निकाले जाते हैं।",
    "step3": "Random Forest कीट की श्रेणी बताता है।",
    "step4": "अपना परिणाम देखें।",
    "result": "पहचान का परिणाम",
    "category": "पहचानी गई कीट श्रेणी",
    "confidence": "पहचान का विश्वास स्तर",
    "history_title": "आपके पिछले परिणाम",
    "no_history": "अभी कोई परिणाम नहीं है। फोटो अपलोड करके शुरू करें।",
    "clear": "इतिहास हटाएं",
    "about_title": "CropGuard AI के बारे में",
    "about_text": "CropGuard AI एक मशीन लर्निंग आधारित कृषि कीट वर्गीकरण सिस्टम है। यह इमेज प्रोसेसिंग और Random Forest मॉडल से कीटों की श्रेणी का अनुमान लगाता है।",
    "model": "मॉडल की जानकारी",
    "image_size": "इमेज साइज",
    "language": "भाषा",
    "upload_hint": "सपोर्टेड फॉर्मेट: JPG, JPEG, PNG",
    "processing": "फोटो का विश्लेषण हो रहा है...",
    "success": "पहचान सफलतापूर्वक पूरी हुई!",
    "error": "पहचान नहीं हो सकी। दूसरी फोटो आजमाएं।",
    "home": "होम"
}

T = HI if st.session_state.language == "Hindi" else EN

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #f3f8f5;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #092f25 0%, #104b38 100%);
}

[data-testid="stSidebar"] * {
    color: #f3fff8 !important;
}

[data-testid="stSidebar"] .stRadio label {
    padding: 9px 5px;
    font-weight: 600;
}

.hero {
    background: linear-gradient(115deg, #0b4936, #16845c);
    padding: 42px 44px;
    border-radius: 22px;
    color: white;
    margin-bottom: 28px;
    box-shadow: 0 10px 30px rgba(12,75,52,.12);
}

.hero h1 {
    font-size: 40px;
    font-weight: 800;
    margin: 0;
    color: white;
}

.hero p {
    color: #e0f5e9;
    font-size: 15px;
    margin-top: 12px;
}

.section-title {
    color: #124d38;
    font-size: 24px;
    font-weight: 800;
    margin: 25px 0 16px 0;
}

.metric-card {
    background: white;
    border: 1px solid #e1ebe4;
    border-radius: 17px;
    padding: 23px;
    min-height: 120px;
    box-shadow: 0 5px 18px rgba(0,0,0,.025);
}

.metric-label {
    color: #7a8b81;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1px;
    text-transform: uppercase;
}

.metric-value {
    color: #15543c;
    font-size: 23px;
    font-weight: 800;
    margin-top: 12px;
}

.info-card {
    background: white;
    border: 1px solid #e0ebe3;
    padding: 24px;
    border-radius: 17px;
    margin-bottom: 15px;
}

.result-card {
    background: #e4f5e9;
    border: 1px solid #b8dfc5;
    border-radius: 16px;
    padding: 24px;
    color: #125436;
}

.small-muted {
    color: #7b8d83;
    font-size: 13px;
}

.stButton > button {
    background: #137451;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 11px 22px;
    font-weight: 700;
    min-height: 43px;
}

.stButton > button:hover {
    background: #0b563b;
    color: white;
    border: none;
}

[data-testid="stFileUploader"] {
    background: white;
    border: 1px dashed #80ad92;
    border-radius: 15px;
    padding: 16px;
}

footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("""
    <div style="padding:18px 4px 22px 4px;">
        <h2 style="color:white;margin:0;">🌿 CropGuard AI</h2>
        <p style="color:#b7d5c7;font-size:13px;">
        Intelligent Agricultural Pest Detection
        </p>
    </div>
    <hr style="border-color:#477363;">
    """, unsafe_allow_html=True)

    st.markdown("### 🧭 Navigation")

    pages = [
        T["dashboard"],
        T["classification"],
        T["history"],
        T["about"]
    ]

    page_map = {
        T["dashboard"]: "Dashboard",
        T["classification"]: "Pest Classification",
        T["history"]: "Prediction History",
        T["about"]: "About Project"
    }

    current_label = next(
        (label for label, page in page_map.items()
         if page == st.session_state.page),
        T["dashboard"]
    )

    selected = st.radio(
        "Navigation",
        pages,
        index=pages.index(current_label),
        label_visibility="collapsed",
        key="navigation"
    )

    st.session_state.page = page_map[selected]

    st.markdown("<hr style='border-color:#477363;'>", unsafe_allow_html=True)

    st.markdown("### ⚙️ " + T["model"])
    st.markdown("**Algorithm:** Random Forest")
    st.markdown("**Decision Trees:** 100")
    st.markdown("**Features:** HSV + HOG + LBP")
    st.markdown("**Image Size:** 128 × 128")

    st.markdown("<hr style='border-color:#477363;'>", unsafe_allow_html=True)

    language_choice = st.selectbox(
        "🌐 " + T["language"],
        ["English", "Hindi"],
        index=0 if st.session_state.language == "English" else 1
    )

    if language_choice != st.session_state.language:
        st.session_state.language = language_choice
        st.rerun()

    st.caption("CropGuard AI • Machine Learning Project")

# ---------------- HERO ----------------
st.markdown("""
<div class="hero">
    <h1>🌿 CropGuard AI</h1>
    <p><b>Smart Crop Pest Classification System</b></p>
    <p>An intelligent machine learning application for agricultural pest detection.</p>
</div>
""", unsafe_allow_html=True)

# ---------------- DASHBOARD ----------------
if st.session_state.page == "Dashboard":

    st.markdown(
        '<div class="section-title">📊 ' + T["dashboard"] + '</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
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

    st.markdown(
        '<div class="section-title">🚀 Get Started</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="info-card">
        Upload a crop pest image and let AI predict its category.
        <br><br>
        <span class="small-muted">Fast image-based pest classification using machine learning.</span>
    </div>
    """, unsafe_allow_html=True)

    if st.button("🚀 " + T["start"], key="start_classification"):
        st.session_state.page = "Pest Classification"
        st.rerun()

    st.markdown('<div class="section-title">📌 ' + T["how"] + '</div>', unsafe_allow_html=True)

    a, b = st.columns(2)

    with a:
        st.markdown('<div class="info-card">📤 <b>01. Upload</b><br><br>' + T["step1"] + '</div>', unsafe_allow_html=True)
        st.markdown('<div class="info-card">🔬 <b>02. Extract</b><br><br>' + T["step2"] + '</div>', unsafe_allow_html=True)

    with b:
        st.markdown('<div class="info-card">🤖 <b>03. Predict</b><br><br>' + T["step3"] + '</div>', unsafe_allow_html=True)
        st.markdown('<div class="info-card">📊 <b>04. Results</b><br><br>' + T["step4"] + '</div>', unsafe_allow_html=True)

# ---------------- CLASSIFICATION ----------------
elif st.session_state.page == "Pest Classification":

    st.markdown(
        '<div class="section-title">🔬 ' + T["classification"] + '</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns([1.15, 0.85], gap="large")

    with left:
        st.markdown('<div class="info-card"><h3>📤 ' + T["upload"] + '</h3></div>', unsafe_allow_html=True)

        uploaded_file = st.file_uploader(
            T["upload_hint"],
            type=["jpg", "jpeg", "png"],
            key="pest_upload"
        )

        if uploaded_file:
            if uploaded_file.size > 20 * 1024 * 1024:
                st.error("Image must be below 20 MB.")
            else:
                image = Image.open(uploaded_file).convert("RGB")

                st.image(
                    image,
                    caption="Uploaded Crop Pest Image",
                    use_container_width=True
                )

                if st.button("🔍 " + T["predict"], use_container_width=True):
                    try:
                        with st.spinner(T["processing"]):
                            prediction = predict_pest(image)

                            confidence = None
                            # Confidence is displayed only if the model supports it.
                            # predict_pest returns the predicted class, so load_model
                            # is not called separately here.

                            st.session_state.prediction = {
                                "category": str(prediction),
                                "confidence": confidence,
                                "time": datetime.now().strftime("%d %b %Y, %I:%M %p"),
                                "image": image
                            }

                            st.session_state.history.insert(
                                0,
                                {
                                    "category": str(prediction),
                                    "time": st.session_state.prediction["time"]
                                }
                            )

                        st.success(T["success"])

                    except Exception as e:
                        st.error(T["error"])
                        st.exception(e)

        if st.session_state.prediction:
            result = st.session_state.prediction

            st.markdown(
                '<div class="result-card"><h3>✅ ' +
                T["result"] + '</h3><h2>' +
                T["category"] + ': ' +
                result["category"] +
                '</h2></div>',
                unsafe_allow_html=True
            )

            st.caption("Prediction time: " + result["time"])

    with right:
        st.markdown(
            '<div class="info-card"><h3>📌 ' + T["how"] + '</h3>'
            '<p>01. 📤 ' + T["step1"] + '</p>'
            '<p>02. 🔬 ' + T["step2"] + '</p>'
            '<p>03. 🤖 ' + T["step3"] + '</p>'
            '<p>04. 📊 ' + T["step4"] + '</p></div>',
            unsafe_allow_html=True
        )

        st.markdown("""
        <div class="info-card">
        <h3>⚙️ Model Details</h3>
        <p><b>Algorithm:</b> Random Forest</p>
        <p><b>Trees:</b> 100</p>
        <p><b>Features:</b> HSV, HOG, LBP</p>
        <p><b>Input:</b> 128 × 128 pixels</p>
        </div>
        """, unsafe_allow_html=True)

# ---------------- HISTORY ----------------
elif st.session_state.page == "Prediction History":

    st.markdown(
        '<div class="section-title">📜 ' + T["history_title"] + '</div>',
        unsafe_allow_html=True
    )

    if not st.session_state.history:
        st.info(T["no_history"])
    else:
        for i, item in enumerate(st.session_state.history):
            st.markdown(
                f"""
                <div class="info-card">
                <b>Prediction #{i+1}</b>
                <h3 style="color:#15543c;">🌿 {item['category']}</h3>
                <span class="small-muted">{item['time']}</span>
                </div>
                """,
                unsafe_allow_html=True
            )

        if st.button("🗑️ " + T["clear"]):
            st.session_state.history = []
            st.session_state.prediction = None
            st.rerun()

# ---------------- ABOUT ----------------
elif st.session_state.page == "About Project":

    st.markdown(
        '<div class="section-title">🌱 ' + T["about_title"] + '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="info-card"><h3>🌿 CropGuard AI</h3><p>' +
        T["about_text"] +
        '</p></div>',
        unsafe_allow_html=True
    )

    st.markdown("### ⚙️ " + T["model"])

    st.table({
        "Parameter": [
            "Algorithm",
            "Number of Trees",
            "Feature Extraction",
            "Image Size",
            "Input Format"
        ],
        "Value": [
            "Random Forest",
            "100",
            "HSV + HOG + LBP",
            "128 × 128",
            "JPG / JPEG / PNG"
        ]
    })

# ---------------- FOOTER ----------------
st.markdown("""
<br><hr>
<div style="text-align:center;color:#82948a;font-size:12px;padding:15px;">
🌿 <b>CropGuard AI</b> | Smart Agricultural Pest Classification
<br>Powered by Machine Learning
</div>
""", unsafe_allow_html=True)
