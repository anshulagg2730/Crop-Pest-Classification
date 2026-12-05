
import sys
import json
import hashlib
from pathlib import Path
from datetime import datetime
from io import BytesIO

import streamlit as st
import numpy as np
import cv2
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.predictor import load_model, extract_features

st.set_page_config(
    page_title="CropGuard AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- SESSION STATE ----------------
DEFAULTS = {
    "language": "English",
    "page": "Dashboard",
    "prediction_history": [],
    "prediction_result": None,
    "image_hash": None
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value

PAGES = [
    "Dashboard",
    "Pest Classification",
    "Prediction History",
    "About Project"
]

TEXT = {
    "English": {
        "tagline": "Intelligent Agricultural Pest Detection",
        "language": "Language",
        "navigation": "Navigation",
        "dashboard": "Dashboard",
        "classification": "Pest Classification",
        "history": "Prediction History",
        "about": "About Project",
        "hero_sub": "Smart Crop Pest Classification System",
        "hero_desc": "An intelligent machine learning application for agricultural pest detection.",
        "dashboard_title": "Project Dashboard",
        "algorithm": "AI Algorithm",
        "trees": "Decision Trees",
        "features": "Feature Extraction",
        "get_started": "Get Started",
        "start": "Start Pest Classification",
        "start_hint": "Upload a crop pest image and let AI predict its category.",
        "class_title": "Pest Image Classification",
        "class_desc": "Upload a clear image of a crop pest to get an AI-based prediction.",
        "upload": "Upload Crop Pest Image",
        "upload_help": "Supported formats: JPG, JPEG and PNG. Maximum size: 20 MB.",
        "how": "How It Works",
        "step1": "Select a clear image of a crop pest.",
        "step2": "HSV, HOG and LBP features are extracted.",
        "step3": "Random Forest classifies the extracted features.",
        "step4": "View the predicted pest category and model scores.",
        "preview": "Image Preview",
        "details": "Image Details",
        "filename": "Filename",
        "dimensions": "Dimensions",
        "size": "File Size",
        "predict": "Predict Pest",
        "clear": "Clear Image",
        "processing": "Analyzing image with CropGuard AI...",
        "success": "Prediction completed successfully!",
        "result": "Prediction Results",
        "category": "Predicted Pest Category",
        "probability": "Prediction Probability",
        "top3": "Top 3 Model Scores",
        "download": "Download Prediction Report",
        "upload_first": "Upload a crop pest image to start classification.",
        "large": "Image is too large. Please upload an image below 20 MB.",
        "history_title": "Your Prediction History",
        "no_history": "No predictions yet. Upload an image to get started.",
        "clear_history": "Clear Prediction History",
        "image": "Image",
        "date": "Date",
        "about_title": "About CropGuard AI",
        "about_text": "CropGuard AI is a machine learning based agricultural pest classification system. It uses image processing and a Random Forest classifier to predict pest categories.",
        "architecture": "Machine Learning Architecture",
        "tech": "Technologies Used",
        "warning": "This application provides machine learning predictions for educational and research purposes. It does not replace professional agricultural diagnosis.",
        "footer": "Smart Crop Pest Classification System",
        "format": "Format",
        "prob_note": "Scores are model outputs and are not guaranteed real-world confidence or accuracy.",
        "error": "Prediction failed"
    },

    "Hindi": {
        "tagline": "बुद्धिमान कृषि कीट पहचान",
        "language": "भाषा",
        "navigation": "नेविगेशन",
        "dashboard": "डैशबोर्ड",
        "classification": "कीट वर्गीकरण",
        "history": "पिछले परिणाम",
        "about": "प्रोजेक्ट के बारे में",
        "hero_sub": "स्मार्ट फसल कीट वर्गीकरण सिस्टम",
        "hero_desc": "कृषि कीटों की पहचान के लिए मशीन लर्निंग आधारित एप्लिकेशन।",
        "dashboard_title": "प्रोजेक्ट डैशबोर्ड",
        "algorithm": "AI एल्गोरिदम",
        "trees": "डिसीजन ट्री",
        "features": "फीचर एक्सट्रैक्शन",
        "get_started": "शुरू करें",
        "start": "कीट वर्गीकरण शुरू करें",
        "start_hint": "फसल के कीट की फोटो अपलोड करें और AI से उसकी श्रेणी पहचानें।",
        "class_title": "कीट की फोटो का वर्गीकरण",
        "class_desc": "AI से कीट की पहचान करने के लिए साफ फोटो अपलोड करें।",
        "upload": "फसल के कीट की फोटो अपलोड करें",
        "upload_help": "मान्य फॉर्मेट: JPG, JPEG और PNG। अधिकतम आकार: 20 MB।",
        "how": "यह कैसे काम करता है",
        "step1": "फसल के कीट की साफ फोटो चुनें।",
        "step2": "HSV, HOG और LBP फीचर निकाले जाते हैं।",
        "step3": "Random Forest फीचर के आधार पर वर्गीकरण करता है।",
        "step4": "पहचानी गई कीट श्रेणी और मॉडल स्कोर देखें।",
        "preview": "फोटो का प्रीव्यू",
        "details": "फोटो की जानकारी",
        "filename": "फाइल का नाम",
        "dimensions": "आकार",
        "size": "फाइल साइज़",
        "predict": "कीट पहचानें",
        "clear": "फोटो हटाएँ",
        "processing": "CropGuard AI फोटो का विश्लेषण कर रहा है...",
        "success": "पहचान सफलतापूर्वक पूरी हुई!",
        "result": "पहचान का परिणाम",
        "category": "पहचानी गई कीट श्रेणी",
        "probability": "मॉडल प्रायिकता",
        "top3": "शीर्ष 3 मॉडल स्कोर",
        "download": "रिपोर्ट डाउनलोड करें",
        "upload_first": "पहचान शुरू करने के लिए कीट की फोटो अपलोड करें।",
        "large": "फोटो 20 MB से बड़ी है। कृपया छोटी फोटो अपलोड करें।",
        "history_title": "पहचान का इतिहास",
        "no_history": "अभी कोई परिणाम नहीं है। शुरू करने के लिए फोटो अपलोड करें।",
        "clear_history": "इतिहास साफ़ करें",
        "image": "फोटो",
        "date": "तारीख",
        "about_title": "CropGuard AI के बारे में",
        "about_text": "CropGuard AI मशीन लर्निंग आधारित कृषि कीट वर्गीकरण सिस्टम है। यह इमेज प्रोसेसिंग और Random Forest classifier से कीट की श्रेणी बताता है।",
        "architecture": "मशीन लर्निंग संरचना",
        "tech": "उपयोग की गई तकनीकें",
        "warning": "यह एप्लिकेशन शैक्षणिक और शोध के लिए है। यह कृषि विशेषज्ञ की सलाह का विकल्प नहीं है।",
        "footer": "स्मार्ट फसल कीट वर्गीकरण सिस्टम",
        "format": "फॉर्मेट",
        "prob_note": "ये मॉडल स्कोर हैं; वास्तविक दुनिया में सटीकता की गारंटी नहीं देते।",
        "error": "पहचान नहीं हो सकी"
    }
}

T = TEXT[st.session_state.language]

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #f4f8f5;
}

header[data-testid="stHeader"] {
    background: transparent;
    height: 2.2rem;
}

header[data-testid="stHeader"] [data-testid="stToolbar"] {
    height: 2.2rem;
}

/* Hide GitHub and edit controls, preserve three-dot menu */
header[data-testid="stHeader"] a[aria-label*="GitHub"],
header[data-testid="stHeader"] button[aria-label*="Edit"],
header[data-testid="stHeader"] button[title*="Edit"],
header[data-testid="stHeader"] a[title*="GitHub"] {
    display: none !important;
}

.block-container {
    max-width: 1320px;
    padding-top: 1rem;
    padding-bottom: 2.5rem;
}

[data-testid="stSidebar"] {
    background: #103328;
}

[data-testid="stSidebar"] * {
    color: #f2f7f3;
}

[data-testid="stSidebar"] hr {
    border-color: #456b5b;
}

.brand-title {
    font-size: 25px;
    font-weight: 800;
    color: white;
    margin-bottom: 5px;
}

.brand-tagline {
    font-size: 17px;
    font-weight: 600;
    color: #c4ddcf;
    margin-bottom: 16px;
}

[data-testid="stSidebar"] [data-testid="stSelectbox"] div[data-baseweb="select"] {
    background: #f7fbf8;
}

[data-testid="stSidebar"] [data-testid="stSelectbox"] div[data-baseweb="select"] * {
    color: #163d2d;
}

.hero {
    background: linear-gradient(115deg, #103f30, #16714d);
    padding: 34px 40px;
    border-radius: 22px;
    color: white;
    margin-bottom: 24px;
    box-shadow: 0 12px 28px rgba(18,76,49,.12);
}

.hero h1 {
    color: white;
    font-size: 40px;
    font-weight: 800;
    margin: 0 0 8px 0;
}

.hero p {
    color: #e0f1e7;
    font-size: 16px;
    margin: 4px 0;
}

.section-heading {
    color: #173f2f;
    font-size: 24px;
    font-weight: 800;
    margin: 24px 0 14px;
}

.metric-card {
    background: white;
    border: 1px solid #e1ebe4;
    border-radius: 17px;
    padding: 22px;
    min-height: 112px;
    box-shadow: 0 5px 16px rgba(21,65,42,.035);
}

.metric-label {
    color: #78877e;
    font-size: 11px;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.metric-value {
    color: #174c34;
    font-size: 22px;
    font-weight: 800;
    margin-top: 10px;
}

.result-card {
    background: #e9f6ee;
    border: 1px solid #b9dfc6;
    border-radius: 18px;
    padding: 24px;
    margin: 14px 0;
}

.result-label {
    color: #467457;
    font-size: 13px;
    font-weight: 700;
    text-transform: uppercase;
}

.result-value {
    color: #155b35;
    font-size: 34px;
    font-weight: 800;
    margin-top: 8px;
}

div.stButton > button,
.stDownloadButton > button {
    background: #176747;
    color: white;
    border: 0;
    border-radius: 11px;
    min-height: 45px;
    font-weight: 700;
}

div.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #104b34;
    color: white;
    border: 0;
}

[data-testid="stFileUploader"] {
    background: white;
    border: 1px dashed #86ae96;
    border-radius: 15px;
    padding: 13px;
}

.footer {
    text-align: center;
    color: #829087;
    font-size: 12px;
    padding-top: 22px;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
with st.sidebar:

    st.markdown(
        '<div class="brand-title">🌿 CropGuard AI</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="brand-tagline">{T["tagline"]}</div>',
        unsafe_allow_html=True
    )

    lang_choice = st.selectbox(
        T["language"],
        ["English", "Hindi"],
        index=0 if st.session_state.language == "English" else 1,
        key="language_picker"
    )

    if lang_choice != st.session_state.language:
        st.session_state.language = lang_choice
        st.rerun()

    st.divider()

    st.markdown(f"### 🧭 {T['navigation']}")

    page_labels = {
        "Dashboard": T["dashboard"],
        "Pest Classification": T["classification"],
        "Prediction History": T["history"],
        "About Project": T["about"]
    }

    selected_page = st.radio(
        "Navigation",
        PAGES,
        index=PAGES.index(st.session_state.page),
        format_func=lambda p: page_labels[p],
        label_visibility="collapsed",
        key="page_navigation"
    )

    if selected_page != st.session_state.page:
        st.session_state.page = selected_page
        st.rerun()

    st.divider()

    st.markdown("### ⚙️ Model Information")
    st.write("**Algorithm:** Random Forest")
    st.write("**Decision Trees:** 100")
    st.write("**Features:** HSV + HOG + LBP")
    st.write("**Image Size:** 128 × 128")

    st.divider()
    st.caption("📁 JPG · JPEG · PNG")
    st.caption("Maximum upload size: 20 MB")

# ---------------- HERO ----------------
st.markdown(
    f"""
    <div class="hero">
        <h1>🌿 CropGuard AI</h1>
        <p><b>{T["hero_sub"]}</b></p>
        <p>{T["hero_desc"]}</p>
    </div>
    """,
    unsafe_allow_html=True
)

# ---------------- DASHBOARD ----------------
if st.session_state.page == "Dashboard":

    st.markdown(
        f'<div class="section-heading">📊 {T["dashboard_title"]}</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    metrics = [
        (c1, T["algorithm"], "Random Forest"),
        (c2, T["trees"], "100 Trees"),
        (c3, T["features"], "HSV + HOG + LBP")
    ]

    for col, label, value in metrics:
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown(
        f'<div class="section-heading">🚀 {T["get_started"]}</div>',
        unsafe_allow_html=True
    )

    st.info(T["start_hint"])

    if st.button(
        f'🔬 {T["start"]}',
        key="start_classification",
        use_container_width=False
    ):
        st.session_state.page = "Pest Classification"
        st.rerun()

# ---------------- CLASSIFICATION ----------------
elif st.session_state.page == "Pest Classification":

    st.markdown(
        f'<div class="section-heading">🔬 {T["class_title"]}</div>',
        unsafe_allow_html=True
    )

    st.write(T["class_desc"])

    left, right = st.columns([1.15, 0.85], gap="large")

    with left:
        with st.container(border=True):
            st.markdown(f"### 📤 {T['upload']}")

            uploaded_file = st.file_uploader(
                T["upload"],
                type=["jpg", "jpeg", "png"],
                key="image_uploader",
                label_visibility="collapsed"
            )

            st.caption(T["upload_help"])

    with right:
        with st.container(border=True):
            st.markdown(f"### ⚙️ {T['how']}")

            for i, step in enumerate(
                [T["step1"], T["step2"], T["step3"], T["step4"]],
                1
            ):
                st.markdown(f"**0{i} —** {step}")

    if uploaded_file is None:
        st.info(T["upload_first"])

    elif uploaded_file.size > 20 * 1024 * 1024:
        st.error(T["large"])

    else:
        try:
            raw = uploaded_file.getvalue()
            current_hash = hashlib.md5(raw).hexdigest()

            image = Image.open(BytesIO(raw)).convert("RGB")

            if current_hash != st.session_state.image_hash:
                st.session_state.prediction_result = None
                st.session_state.image_hash = current_hash

            st.markdown(
                f'<div class="section-heading">🖼️ {T["preview"]}</div>',
                unsafe_allow_html=True
            )

            preview, details = st.columns([1, 1])

            with preview:
                st.image(
                    image,
                    caption=uploaded_file.name,
                    use_container_width=True
                )

            with details:
                with st.container(border=True):
                    st.markdown(f"### 📋 {T['details']}")
                    st.write(f'**{T["filename"]}:** {uploaded_file.name}')
                    st.write(f'**{T["dimensions"]}:** {image.width} × {image.height}')
                    st.write(f'**{T["size"]}:** {uploaded_file.size / 1024:.2f} KB')
                    st.write(f'**{T["format"]}:** RGB')

            pcol, ccol = st.columns(2)

            with pcol:
                predict_clicked = st.button(
                    f'🔍 {T["predict"]}',
                    use_container_width=True
                )

            with ccol:
                clear_clicked = st.button(
                    f'↻ {T["clear"]}',
                    use_container_width=True
                )

            if clear_clicked:
                st.session_state.prediction_result = None
                st.session_state.image_hash = None
                st.rerun()

            if predict_clicked:
                with st.spinner(T["processing"]):

                    img_bgr = cv2.cvtColor(
                        np.array(image),
                        cv2.COLOR_RGB2BGR
                    )

                    features = extract_features(img_bgr)
                    model = load_model()
                    prediction = model.predict(features)[0]

                    top_predictions = []
                    confidence = None

                    if hasattr(model, "predict_proba"):
                        probs = model.predict_proba(features)[0]
                        inds = np.argsort(probs)[::-1][:3]

                        top_predictions = [
                            {
                                "category": str(model.classes_[i]),
                                "probability": float(probs[i])
                            }
                            for i in inds
                        ]

                        matches = np.where(model.classes_ == prediction)[0]

                        if len(matches):
                            confidence = float(
                                probs[matches[0]] * 100
                            )

                    result = {
                        "prediction": str(prediction),
                        "confidence": confidence,
                        "top_predictions": top_predictions,
                        "filename": uploaded_file.name,
                        "timestamp": datetime.now().strftime(
                            "%d-%m-%Y %H:%M:%S"
                        )
                    }

                    st.session_state.prediction_result = result
                    st.session_state.prediction_history.insert(
                        0, result.copy()
                    )
                    st.session_state.prediction_history = (
                        st.session_state.prediction_history[:20]
                    )

                    st.success(T["success"])

            result = st.session_state.prediction_result

            if result and current_hash == st.session_state.image_hash:

                st.markdown(
                    f'<div class="section-heading">📊 {T["result"]}</div>',
                    unsafe_allow_html=True
                )

                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="result-label">{T["category"]}</div>
                        <div class="result-value">
                            Category {result["prediction"]}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                if result["confidence"] is not None:
                    st.metric(
                        T["probability"],
                        f'{result["confidence"]:.2f}%'
                    )

                if result["top_predictions"]:
                    st.markdown(f"### 🏆 {T['top3']}")

                    for item in result["top_predictions"]:
                        st.write(
                            f'**Category {item["category"]}** — '
                            f'{item["probability"] * 100:.2f}%'
                        )

                        st.progress(
                            min(max(item["probability"], 0.0), 1.0)
                        )

                st.caption(T["prob_note"])

                report = {
                    "project": "CropGuard AI",
                    "algorithm": "Random Forest",
                    "number_of_trees": 100,
                    "predicted_category": result["prediction"],
                    "confidence_percent": result["confidence"],
                    "top_predictions": result["top_predictions"],
                    "image_filename": result["filename"],
                    "prediction_time": result["timestamp"]
                }

                st.download_button(
                    f'⬇️ {T["download"]}',
                    data=json.dumps(report, indent=2),
                    file_name="CropGuard_AI_Report.json",
                    mime="application/json",
                    use_container_width=True
                )

        except Exception as e:
            st.error(f'{T["error"]}: {e}')

# ---------------- HISTORY ----------------
elif st.session_state.page == "Prediction History":

    st.markdown(
        f'<div class="section-heading">📚 {T["history_title"]}</div>',
        unsafe_allow_html=True
    )

    if st.session_state.prediction_history:

        for i, item in enumerate(
            st.session_state.prediction_history,
            1
        ):
            with st.container(border=True):
                st.markdown(
                    f'### {i}. Category {item["prediction"]}'
                )

                st.write(f'**{T["image"]}:** {item["filename"]}')
                st.write(f'**{T["date"]}:** {item["timestamp"]}')

                if item["confidence"] is not None:
                    st.write(
                        f'**{T["probability"]}:** '
                        f'{item["confidence"]:.2f}%'
                    )

        if st.button(f'🗑️ {T["clear_history"]}'):
            st.session_state.prediction_history = []
            st.rerun()

    else:
        st.info(T["no_history"])

# ---------------- ABOUT ----------------
elif st.session_state.page == "About Project":

    st.markdown(
        f'<div class="section-heading">🌿 {T["about_title"]}</div>',
        unsafe_allow_html=True
    )

    st.write(T["about_text"])

    with st.container(border=True):
        st.markdown(f"### 🧠 {T['architecture']}")
        st.write("**Algorithm:** Random Forest Classifier")
        st.write("**Number of Trees:** 100")
        st.write("**Color Features:** HSV Histogram")
        st.write("**Shape and Texture:** HOG")
        st.write("**Texture Features:** Local Binary Patterns")
        st.write("**Image Dimensions:** 128 × 128")

    with st.container(border=True):
        st.markdown(f"### 🛠️ {T['tech']}")
        st.write(
            "Python · Streamlit · OpenCV · Scikit-learn · "
            "NumPy · Scikit-image · Joblib"
        )

    st.warning(T["warning"])

# ---------------- FOOTER ----------------
st.markdown(
    f"""
    <div class="footer">
        <b>🌿 CropGuard AI</b><br>
        {T["footer"]}<br><br>
        Python · Streamlit · OpenCV · Scikit-learn<br>
        © 2026 CropGuard AI
    </div>
    """,
    unsafe_allow_html=True
)
