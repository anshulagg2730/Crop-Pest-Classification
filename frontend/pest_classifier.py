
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

# -------------------- LANGUAGE --------------------

TEXT = {
    "English": {
        "tagline": "Intelligent Agricultural Pest Detection",
        "dashboard": "Dashboard",
        "classify": "Pest Classification",
        "history": "Prediction History",
        "about": "About Project",
        "nav": "Navigation",
        "model": "Model Information",
        "algorithm": "AI Algorithm",
        "trees": "Decision Trees",
        "features": "Feature Extraction",
        "size": "Image Size",
        "hero": "Smart Crop Pest Classification System",
        "desc": "An intelligent machine learning application for agricultural pest classification.",
        "start": "🚀 Start Pest Classification",
        "start_desc": "Upload a crop pest image and let AI predict its category.",
        "classify_title": "Analyze Your Crop Image",
        "upload": "Upload Pest Image",
        "upload_help": "Choose a clear JPG, JPEG or PNG image.",
        "how": "How It Works",
        "step1": "Upload the pest image",
        "step2": "Extract HSV, HOG and LBP features",
        "step3": "Random Forest predicts the category",
        "step4": "View prediction and probability scores",
        "preview": "Image Preview",
        "details": "Image Details",
        "filename": "Filename",
        "dimensions": "Dimensions",
        "filesize": "File Size",
        "predict": "🔍 Predict Pest",
        "clear": "↻ Clear Image",
        "analyzing": "Analyzing image...",
        "success": "Prediction completed successfully!",
        "failed": "Prediction failed",
        "too_large": "Image must be below 20 MB.",
        "prompt": "Upload an image to start classification.",
        "results": "Prediction Results",
        "predicted": "Predicted Pest Category",
        "confidence": "Model Probability",
        "top3": "Top 3 Predictions",
        "disclaimer": "Model probabilities are not guaranteed real-world accuracy.",
        "download": "⬇️ Download Prediction Report",
        "history_title": "Prediction History",
        "clear_history": "Clear History",
        "no_history": "No predictions yet.",
        "date": "Date & Time",
        "about_title": "About CropGuard AI",
        "about_desc": "CropGuard AI uses machine learning to classify agricultural pest images using a Random Forest model and image features.",
        "tech": "Technologies Used",
        "warning": "For educational and research purposes. Not a replacement for professional agricultural diagnosis.",
        "bad_image": "Unable to open image. Please upload a valid JPG or PNG.",
        "no_conf": "Probability scores are unavailable.",
        "footer": "Smart Crop Pest Classification System"
    },
    "हिंदी": {
        "tagline": "स्मार्ट कृषि कीट पहचान प्रणाली",
        "dashboard": "डैशबोर्ड",
        "classify": "कीट वर्गीकरण",
        "history": "प्रीडिक्शन हिस्ट्री",
        "about": "प्रोजेक्ट के बारे में",
        "nav": "नेविगेशन",
        "model": "मॉडल की जानकारी",
        "algorithm": "AI एल्गोरिदम",
        "trees": "डिसीजन ट्री",
        "features": "फीचर एक्सट्रैक्शन",
        "size": "इमेज साइज़",
        "hero": "स्मार्ट फसल कीट वर्गीकरण प्रणाली",
        "desc": "कृषि कीटों की पहचान करने वाला मशीन लर्निंग एप्लिकेशन।",
        "start": "🚀 कीट वर्गीकरण शुरू करें",
        "start_desc": "कीट की इमेज अपलोड करें और AI से उसकी श्रेणी जानें।",
        "classify_title": "अपनी फसल की इमेज का विश्लेषण करें",
        "upload": "कीट की इमेज अपलोड करें",
        "upload_help": "साफ JPG, JPEG या PNG इमेज चुनें।",
        "how": "यह कैसे काम करता है",
        "step1": "कीट की इमेज अपलोड करें",
        "step2": "HSV, HOG और LBP फीचर्स निकालें",
        "step3": "Random Forest श्रेणी का अनुमान लगाता है",
        "step4": "परिणाम और Probability देखें",
        "preview": "इमेज प्रीव्यू",
        "details": "इमेज की जानकारी",
        "filename": "फाइल का नाम",
        "dimensions": "डायमेंशन",
        "filesize": "फाइल साइज़",
        "predict": "🔍 कीट की पहचान करें",
        "clear": "↻ इमेज हटाएँ",
        "analyzing": "इमेज का विश्लेषण हो रहा है...",
        "success": "प्रीडिक्शन सफलतापूर्वक पूरा हुआ!",
        "failed": "प्रीडिक्शन असफल",
        "too_large": "इमेज 20 MB से छोटी होनी चाहिए।",
        "prompt": "वर्गीकरण शुरू करने के लिए इमेज अपलोड करें।",
        "results": "प्रीडिक्शन परिणाम",
        "predicted": "अनुमानित कीट श्रेणी",
        "confidence": "मॉडल Probability",
        "top3": "टॉप 3 अनुमान",
        "disclaimer": "मॉडल Probability वास्तविक दुनिया की गारंटीड सटीकता नहीं है।",
        "download": "⬇️ प्रीडिक्शन रिपोर्ट डाउनलोड करें",
        "history_title": "प्रीडिक्शन हिस्ट्री",
        "clear_history": "हिस्ट्री साफ करें",
        "no_history": "अभी कोई प्रीडिक्शन नहीं है।",
        "date": "तारीख और समय",
        "about_title": "CropGuard AI के बारे में",
        "about_desc": "CropGuard AI मशीन लर्निंग आधारित कृषि कीट वर्गीकरण एप्लिकेशन है। यह Random Forest और इमेज फीचर्स की मदद से कीटों की श्रेणी का अनुमान लगाता है।",
        "tech": "इस्तेमाल की गई टेक्नोलॉजी",
        "warning": "यह शैक्षणिक और शोध उद्देश्यों के लिए है। कृषि विशेषज्ञ की सलाह का विकल्प नहीं है।",
        "bad_image": "इमेज नहीं खुल सकी। सही JPG या PNG अपलोड करें।",
        "no_conf": "Probability उपलब्ध नहीं है।",
        "footer": "स्मार्ट फसल कीट वर्गीकरण प्रणाली"
    }
}

# -------------------- SESSION STATE --------------------

defaults = {
    "language": "English",
    "page": "Dashboard",
    "prediction_result": None,
    "prediction_history": [],
    "image_hash": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


def go_to_classifier():
    st.session_state.page = "Pest Classification"


def clear_image():
    st.session_state.prediction_result = None
    st.session_state.image_hash = None
    st.session_state.pop("image_uploader", None)


def change_language():
    st.session_state.language = st.session_state.language_picker


lang = st.session_state.language
t = TEXT[lang]

# -------------------- CUSTOM CSS --------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Noto+Sans+Devanagari:wght@400;500;600;700;800&display=swap');

:root {
    --forest: #103d2e;
    --green: #176747;
    --mint: #eaf5ee;
    --ink: #173b2d;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', 'Noto Sans Devanagari', sans-serif;
}

.stApp {
    background: #f4f8f5;
    color: #183b2e;
}

.block-container {
    max-width: 1380px;
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d2b22, #123d2e);
}

[data-testid="stSidebar"] * {
    color: #f1f8f3;
}

[data-testid="stSidebar"] hr {
    border-color: #426657;
}

.hero {
    background: linear-gradient(115deg, #103d2e, #176747, #20845c);
    padding: 36px;
    border-radius: 22px;
    color: white;
    margin-bottom: 28px;
    box-shadow: 0 12px 30px #174c341c;
}

.hero h1 {
    color: white;
    font-size: clamp(30px, 4vw, 42px);
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #d9eee2;
    font-size: 15px;
}

.section-title {
    color: #173e2e;
    font-size: 24px;
    font-weight: 800;
    margin: 20px 0 14px;
}

.metric-card {
    background: white;
    border: 1px solid #e0ebe3;
    border-radius: 16px;
    padding: 22px;
    min-height: 112px;
    box-shadow: 0 5px 18px #173e2e08;
}

.metric-label {
    color: #7a8c80;
    font-size: 11px;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.metric-value {
    color: #17583a;
    font-size: 21px;
    font-weight: 800;
    margin-top: 12px;
}

.panel {
    background: white;
    border: 1px solid #e0ebe3;
    border-radius: 17px;
    padding: 22px;
    box-shadow: 0 5px 18px #173e2e08;
}

.upload-panel {
    background: linear-gradient(145deg, white, #f1f8f3);
    border: 1px dashed #8bb99c;
    border-radius: 16px;
    padding: 20px;
}

.result-card {
    background: linear-gradient(120deg, #e8f6ed, #f6fbf7);
    border: 1px solid #b9dec6;
    border-radius: 18px;
    padding: 24px;
    margin: 12px 0;
}

.result-label {
    color: #527b60;
    font-size: 12px;
    font-weight: 800;
    text-transform: uppercase;
}

.result-value {
    color: #145b36;
    font-size: 32px;
    font-weight: 800;
    margin-top: 8px;
}

div.stButton > button,
.stDownloadButton > button {
    background: #176747;
    color: white;
    border: 1px solid #176747;
    border-radius: 11px;
    min-height: 44px;
    font-weight: 700;
}

div.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #104b34;
    color: white;
    border-color: #104b34;
}

div[data-testid="stFileUploader"] section {
    background: #f0f7f2;
    border: 1px dashed #83b397;
    border-radius: 13px;
}

div[data-testid="stFileUploader"] button {
    background: #176747;
    color: white;
    border-radius: 9px;
}

[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e0ebe3;
    padding: 14px;
    border-radius: 13px;
}

.footer {
    text-align: center;
    color: #829087;
    font-size: 12px;
    padding-top: 18px;
}

#MainMenu, footer {
    visibility: hidden;
}

header[data-testid="stHeader"] {
    background: transparent;
    visibility: hidden;
    height: 0;
}

@media (max-width: 800px) {
    .block-container {
        padding: 1rem;
    }
    .hero {
        padding: 24px;
    }
    .metric-value {
        font-size: 18px;
    }
}
</style>
""", unsafe_allow_html=True)

# -------------------- SIDEBAR --------------------

with st.sidebar:
    st.markdown("## 🌿 CropGuard AI")
    st.caption(t["tagline"])
    st.divider()

    st.markdown("**LANGUAGE / भाषा**")

    st.radio(
        "Select language",
        ["English", "हिंदी"],
        key="language_picker",
        horizontal=True,
        label_visibility="collapsed",
        index=0 if lang == "English" else 1,
        on_change=change_language
    )

    lang = st.session_state.language
    t = TEXT[lang]

    st.divider()
    st.markdown(f"### 🧭 {t['nav']}")

    pages = [
        t["dashboard"],
        t["classify"],
        t["history"],
        t["about"]
    ]

    page_map = {
        t["dashboard"]: "Dashboard",
        t["classify"]: "Pest Classification",
        t["history"]: "Prediction History",
        t["about"]: "About Project"
    }

    current_label = {
        "Dashboard": t["dashboard"],
        "Pest Classification": t["classify"],
        "Prediction History": t["history"],
        "About Project": t["about"]
    }[st.session_state.page]

    selected_page = st.radio(
        "Navigation",
        pages,
        index=pages.index(current_label),
        key="navigation_picker",
        label_visibility="collapsed"
    )

    st.session_state.page = page_map[selected_page]

    st.divider()
    st.markdown(f"### 🤖 {t['model']}")

    st.write(f"**{t['algorithm']}:** Random Forest")
    st.write(f"**{t['trees']}:** 100")
    st.write(f"**{t['features']}:** HSV + HOG + LBP")
    st.write(f"**{t['size']}:** 128 × 128")

    st.divider()
    st.markdown("### 📁 Supported Images")
    st.write("JPG · JPEG · PNG")
    st.caption("Maximum upload size: 20 MB")

# -------------------- HERO --------------------

st.markdown(f"""
<div class="hero">
    <h1>🌿 CropGuard AI</h1>
    <p><b>{t['hero']}</b></p>
    <p>{t['desc']}</p>
</div>
""", unsafe_allow_html=True)

# -------------------- DASHBOARD --------------------

if st.session_state.page == "Dashboard":

    st.markdown(
        f'<div class="section-title">📊 {t["dashboard"]}</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    cards = [
        (t["algorithm"], "Random Forest"),
        (t["trees"], "100"),
        (t["features"], "HSV + HOG + LBP")
    ]

    for col, (label, value) in zip([c1, c2, c3], cards):
        with col:
            st.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-label">{label}</div>'
                f'<div class="metric-value">{value}</div>'
                f'</div>',
                unsafe_allow_html=True
            )

    st.markdown(
        f'<div class="section-title">🚀 {t["start"]}</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="panel">{t["start_desc"]}</div>',
        unsafe_allow_html=True
    )

    st.write("")

    st.button(
        t["start"],
        type="primary",
        on_click=go_to_classifier
    )

# -------------------- CLASSIFICATION --------------------

elif st.session_state.page == "Pest Classification":

    st.markdown(
        f'<div class="section-title">🔬 {t["classify_title"]}</div>',
        unsafe_allow_html=True
    )

    left, right = st.columns([1.15, 0.85], gap="large")

    with left:
        st.markdown('<div class="upload-panel">', unsafe_allow_html=True)

        st.markdown(f"### 📤 {t['upload']}")

        uploaded_file = st.file_uploader(
            t["upload_help"],
            type=["jpg", "jpeg", "png"],
            key="image_uploader"
        )

        st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown(f"### 📌 {t['how']}")

        for number, step in enumerate(
            [t["step1"], t["step2"], t["step3"], t["step4"]],
            start=1
        ):
            st.markdown(f"**0{number} — {step}**")
            st.write("")

        st.markdown("</div>", unsafe_allow_html=True)

    if uploaded_file is None:
        st.info(t["prompt"])

    elif uploaded_file.size > 20 * 1024 * 1024:
        st.error(t["too_large"])

    else:
        try:
            image_bytes = uploaded_file.getvalue()
            current_hash = hashlib.md5(image_bytes).hexdigest()

            if current_hash != st.session_state.image_hash:
                st.session_state.prediction_result = None
                st.session_state.image_hash = current_hash

            image = Image.open(
                BytesIO(image_bytes)
            ).convert("RGB")

            st.markdown(
                f'<div class="section-title">🖼️ {t["preview"]}</div>',
                unsafe_allow_html=True
            )

            preview_col, detail_col = st.columns(2, gap="large")

            with preview_col:
                st.image(
                    image,
                    caption=uploaded_file.name,
                    use_container_width=True
                )

            with detail_col:
                st.markdown('<div class="panel">', unsafe_allow_html=True)
                st.markdown(f"### 📋 {t['details']}")
                st.write(f"**{t['filename']}:** {uploaded_file.name}")
                st.write(f"**{t['dimensions']}:** {image.width} × {image.height}")
                st.write(f"**{t['filesize']}:** {uploaded_file.size / 1024:.2f} KB")
                st.markdown("</div>", unsafe_allow_html=True)

            action_col, clear_col = st.columns(2)

            with action_col:
                predict_clicked = st.button(
                    t["predict"],
                    type="primary",
                    use_container_width=True
                )

            with clear_col:
                st.button(
                    t["clear"],
                    on_click=clear_image,
                    use_container_width=True
                )

            if predict_clicked:

                with st.spinner(t["analyzing"]):

                    try:
                        image_bgr = cv2.cvtColor(
                            np.array(image),
                            cv2.COLOR_RGB2BGR
                        )

                        features = extract_features(image_bgr)
                        model = load_model()

                        prediction = model.predict(features)[0]

                        top_predictions = []
                        confidence = None

                        if hasattr(model, "predict_proba"):

                            probabilities = model.predict_proba(features)[0]

                            top_indices = np.argsort(
                                probabilities
                            )[::-1][:3]

                            for idx in top_indices:
                                top_predictions.append({
                                    "category": str(model.classes_[idx]),
                                    "probability": float(probabilities[idx])
                                })

                            matches = np.where(
                                model.classes_ == prediction
                            )[0]

                            if len(matches):
                                confidence = float(
                                    probabilities[matches[0]] * 100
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

                        st.success(t["success"])

                    except Exception as error:
                        st.error(f"{t['failed']}: {error}")

            result = st.session_state.prediction_result

            if result and current_hash == st.session_state.image_hash:

                st.markdown(
                    f'<div class="section-title">📊 {t["results"]}</div>',
                    unsafe_allow_html=True
                )

                st.markdown(
                    f'<div class="result-card">'
                    f'<div class="result-label">{t["predicted"]}</div>'
                    f'<div class="result-value">Category {result["prediction"]}</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )

                if result["confidence"] is not None:
                    st.metric(
                        t["confidence"],
                        f'{result["confidence"]:.2f}%'
                    )

                if result["top_predictions"]:

                    st.markdown(f"### 🏆 {t['top3']}")

                    for item in result["top_predictions"]:
                        st.write(
                            f'**Category {item["category"]}** — '
                            f'{item["probability"] * 100:.2f}%'
                        )

                        st.progress(
                            min(max(item["probability"], 0.0), 1.0)
                        )

                else:
                    st.caption(t["no_conf"])

                st.caption(t["disclaimer"])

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
                    t["download"],
                    data=json.dumps(
                        report,
                        indent=4,
                        ensure_ascii=False
                    ),
                    file_name="CropGuard_AI_Report.json",
                    mime="application/json",
                    use_container_width=True
                )

        except Exception:
            st.error(t["bad_image"])

# -------------------- HISTORY --------------------

elif st.session_state.page == "Prediction History":

    st.markdown(
        f'<div class="section-title">📚 {t["history"]}</div>',
        unsafe_allow_html=True
    )

    history = st.session_state.prediction_history

    if history:

        for index, item in enumerate(history, start=1):

            with st.container(border=True):

                col1, col2 = st.columns([1, 2])

                with col1:
                    st.markdown(
                        f"### {index}. Category {item['prediction']}"
                    )

                with col2:
                    st.write(f"**{t['filename']}:** {item['filename']}")
                    st.write(f"**{t['date']}:** {item['timestamp']}")

                    if item["confidence"] is not None:
                        st.write(
                            f"**{t['confidence']}:** "
                            f"{item['confidence']:.2f}%"
                        )

        if st.button(t["clear_history"]):
            st.session_state.prediction_history = []
            st.session_state.prediction_result = None
            st.rerun()

    else:
        st.info(t["no_history"])

# -------------------- ABOUT --------------------

elif st.session_state.page == "About Project":

    st.markdown(
        f'<div class="section-title">🌿 {t["about_title"]}</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="panel">{t["about_desc"]}</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="section-title">🧠 Machine Learning Architecture</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.write("**Algorithm:** Random Forest Classifier")
        st.write("**Decision Trees:** 100")
        st.write("**Color Features:** HSV Histogram")
        st.write("**Shape Features:** HOG")
        st.write("**Texture Features:** Local Binary Patterns")
        st.write("**Image Size:** 128 × 128")
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown(f"### 🛠️ {t['tech']}")

        for technology in [
            "Python",
            "Streamlit",
            "OpenCV",
            "Scikit-learn",
            "NumPy",
            "Scikit-image",
            "Joblib"
        ]:
            st.write(f"• {technology}")

        st.markdown("</div>", unsafe_allow_html=True)

    st.warning(t["warning"])

# -------------------- FOOTER --------------------

st.divider()

st.markdown(
    f'<div class="footer">'
    f'<b>🌿 CropGuard AI</b><br>{t["footer"]}'
    '<br><br>Built with Python · Streamlit · OpenCV · Scikit-learn'
    '<br>© 2026 CropGuard AI'
    '</div>',
    unsafe_allow_html=True
)
