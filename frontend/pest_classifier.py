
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

# --------------------------------------------------
# PROJECT IMPORTS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.predictor import load_model, extract_features


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="CropGuard AI | Smart Pest Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if "image_hash" not in st.session_state:
    st.session_state.image_hash = None


def clear_all():
    st.session_state.prediction_result = None
    st.session_state.image_hash = None
    st.session_state.image_uploader = None


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #f5f8f6;
}

.block-container {
    max-width: 1300px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: #102d24;
}

[data-testid="stSidebar"] * {
    color: #f1f7f3;
}

[data-testid="stSidebar"] hr {
    border-color: #456357;
}

.hero {
    background: linear-gradient(120deg, #103d2e, #19734e);
    padding: 38px 40px;
    border-radius: 22px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 38px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #d7eee1;
    font-size: 15px;
    margin-bottom: 0;
}

.section-heading {
    color: #183d2d;
    font-size: 24px;
    font-weight: 800;
    margin: 25px 0 15px 0;
}

.metric-card {
    background: white;
    border: 1px solid #e1ebe4;
    border-radius: 16px;
    padding: 21px;
    min-height: 112px;
}

.metric-label {
    color: #75877c;
    font-size: 12px;
    font-weight: 700;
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
    padding: 25px;
    margin: 15px 0;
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

.small-note {
    color: #77867d;
    font-size: 12px;
}

div.stButton > button {
    background: #176747;
    color: white;
    border: none;
    border-radius: 10px;
    min-height: 45px;
    font-weight: 700;
}

div.stButton > button:hover {
    background: #104b34;
    color: white;
    border: none;
}

.stDownloadButton > button {
    background: #176747;
    color: white;
    border-radius: 10px;
    min-height: 45px;
    font-weight: 700;
}

.footer {
    text-align: center;
    color: #829087;
    font-size: 12px;
    padding-top: 25px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("## 🌿 CropGuard AI")
    st.caption("Intelligent Agricultural Pest Detection")

    st.divider()

    st.markdown("### 🧭 Navigation")

    page = st.radio(
        "Navigate",
        ["Dashboard", "Pest Classification", "Prediction History", "About Project"],
        label_visibility="collapsed"
    )

    st.divider()

    st.markdown("### 🤖 Model Information")
    st.write("**Algorithm:** Random Forest")
    st.write("**Decision Trees:** 100")
    st.write("**Features:** HSV + HOG + LBP")
    st.write("**Image Size:** 128 × 128")

    st.divider()

    st.markdown("### 📁 Supported Images")
    st.write("JPG · JPEG · PNG")
    st.caption("Maximum upload size: 20 MB")


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>🌿 CropGuard AI</h1>
    <p><b>Smart Crop Pest Classification System</b></p>
    <p>
        An intelligent machine learning application for
        image-based agricultural pest classification.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# DASHBOARD PAGE
# --------------------------------------------------

if page == "Dashboard":

    st.markdown(
        '<div class="section-heading">📊 Project Dashboard</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">AI Algorithm</div>
            <div class="metric-value">Random Forest</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Decision Trees</div>
            <div class="metric-value">100 Trees</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Feature Extraction</div>
            <div class="metric-value">HSV + HOG + LBP</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-heading">🚀 Get Started</div>',
        unsafe_allow_html=True
    )

    st.info(
        "Open Pest Classification from the sidebar "
        "to upload an image and predict its pest category."
    )

    if st.button("🔬 Start Pest Classification"):
        st.session_state["go_classification"] = True
        st.rerun()


# --------------------------------------------------
# PEST CLASSIFICATION PAGE
# --------------------------------------------------

elif page == "Pest Classification":

    st.markdown(
        '<div class="section-heading">🔬 Pest Image Classification</div>',
        unsafe_allow_html=True
    )

    st.write(
        "Upload a clear image of a crop pest to get an AI-based prediction."
    )

    left, right = st.columns([1.2, 0.8], gap="large")

    with left:

        with st.container(border=True):

            st.markdown("### 📤 Upload Image")

            uploaded_file = st.file_uploader(
                "Choose a crop pest image",
                type=["jpg", "jpeg", "png"],
                key="image_uploader"
            )

            st.caption(
                "Supported formats: JPG, JPEG and PNG. Maximum size: 20 MB."
            )

    with right:

        with st.container(border=True):

            st.markdown("### ⚙️ How It Works")

            st.write("**01 — Upload**")
            st.caption("Select an image of a crop pest.")

            st.write("**02 — Feature Extraction**")
            st.caption("HSV, HOG and LBP features are extracted.")

            st.write("**03 — Classification**")
            st.caption("Random Forest processes the extracted features.")

            st.write("**04 — Results**")
            st.caption("View the predicted category and probability scores.")

    if uploaded_file:

        if uploaded_file.size > 20 * 1024 * 1024:
            st.error("Image is too large. Please upload an image below 20 MB.")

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
                    '<div class="section-heading">🖼️ Image Preview</div>',
                    unsafe_allow_html=True
                )

                preview, details = st.columns([1, 1])

                with preview:
                    st.image(
                        image,
                        caption="Uploaded Crop Pest Image",
                        use_container_width=True
                    )

                with details:

                    with st.container(border=True):

                        st.markdown("### 📋 Image Details")

                        st.write(f"**Filename:** {uploaded_file.name}")
                        st.write(
                            f"**Dimensions:** {image.width} × {image.height}"
                        )
                        st.write(
                            f"**File Size:** {uploaded_file.size / 1024:.2f} KB"
                        )
                        st.write("**Format:** RGB")

                st.divider()

                predict_col, clear_col = st.columns(2)

                with predict_col:
                    predict_clicked = st.button(
                        "🔍 Predict Pest",
                        use_container_width=True
                    )

                with clear_col:
                    st.button(
                        "↻ Clear Image",
                        on_click=clear_all,
                        use_container_width=True
                    )

                # ------------------------------------------
                # PREDICTION
                # ------------------------------------------

                if predict_clicked:

                    with st.spinner(
                        "Analyzing image with CropGuard AI..."
                    ):

                        try:

                            image_array = np.array(image)

                            image_bgr = cv2.cvtColor(
                                image_array,
                                cv2.COLOR_RGB2BGR
                            )

                            features = extract_features(image_bgr)

                            model = load_model()

                            prediction = model.predict(features)[0]

                            probabilities = None
                            top_predictions = []
                            confidence = None

                            if hasattr(model, "predict_proba"):

                                probabilities = model.predict_proba(features)[0]

                                top_indices = np.argsort(
                                    probabilities
                                )[::-1][:3]

                                for index in top_indices:

                                    top_predictions.append({
                                        "category": str(model.classes_[index]),
                                        "probability": float(
                                            probabilities[index]
                                        )
                                    })

                                matching = np.where(
                                    model.classes_ == prediction
                                )[0]

                                if len(matching) > 0:
                                    confidence = float(
                                        probabilities[matching[0]] * 100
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
                                st.session_state.prediction_history[:10]
                            )

                            st.success("Prediction completed successfully!")

                        except Exception as error:
                            st.error(f"Prediction failed: {error}")

                # ------------------------------------------
                # RESULT DISPLAY
                # ------------------------------------------

                result = st.session_state.prediction_result

                if result and current_hash == st.session_state.image_hash:

                    st.markdown(
                        '<div class="section-heading">📊 Prediction Results</div>',
                        unsafe_allow_html=True
                    )

                    st.markdown(f"""
                    <div class="result-card">
                        <div class="result-label">Predicted Pest Category</div>
                        <div class="result-value">
                            Category {result["prediction"]}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    if result["confidence"] is not None:

                        st.metric(
                            "Prediction Probability",
                            f'{result["confidence"]:.2f}%'
                        )

                    if result["top_predictions"]:

                        st.markdown("### 🏆 Top 3 Predictions")

                        for item in result["top_predictions"]:

                            st.write(
                                f'**Category {item["category"]}**'
                                f' — {item["probability"] * 100:.2f}%'
                            )

                            st.progress(
                                min(
                                    max(item["probability"], 0.0),
                                    1.0
                                )
                            )

                    st.caption(
                        "Probabilities are model outputs and are not "
                        "guaranteed real-world confidence or accuracy."
                    )

                    # --------------------------------------
                    # DOWNLOAD REPORT
                    # --------------------------------------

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
                        "⬇️ Download Prediction Report",
                        data=json.dumps(report, indent=4),
                        file_name="CropGuard_AI_Report.json",
                        mime="application/json",
                        use_container_width=True
                    )

            except Exception as error:
                st.error(f"Unable to process image: {error}")

    else:

        st.info(
            "👆 Upload a crop pest image to start classification."
        )


# --------------------------------------------------
# PREDICTION HISTORY PAGE
# --------------------------------------------------

elif page == "Prediction History":

    st.markdown(
        '<div class="section-heading">📚 Prediction History</div>',
        unsafe_allow_html=True
    )

    history = st.session_state.prediction_history

    if history:

        for index, item in enumerate(history, start=1):

            with st.container(border=True):

                st.markdown(f"### {index}. Category {item['prediction']}")

                st.write(f"**Image:** {item['filename']}")
                st.write(f"**Date:** {item['timestamp']}")

                if item["confidence"] is not None:
                    st.write(
                        f"**Probability:** {item['confidence']:.2f}%"
                    )

        if st.button("🗑️ Clear Prediction History"):
            st.session_state.prediction_history = []
            st.session_state.prediction_result = None
            st.rerun()

    else:

        st.info(
            "No prediction history available. "
            "Make your first prediction to see it here."
        )


# --------------------------------------------------
# ABOUT PROJECT PAGE
# --------------------------------------------------

elif page == "About Project":

    st.markdown(
        '<div class="section-heading">🌿 About CropGuard AI</div>',
        unsafe_allow_html=True
    )

    st.write("""
    CropGuard AI is a machine learning based agricultural pest
    classification application.

    It analyzes uploaded crop pest images and predicts their
    corresponding category using a Random Forest classifier.
    """)

    with st.container(border=True):

        st.markdown("### 🧠 Machine Learning Architecture")

        st.write("**Algorithm:** Random Forest Classifier")
        st.write("**Number of Trees:** 100")
        st.write("**Color Features:** HSV Histogram")
        st.write("**Shape and Texture:** HOG")
        st.write("**Texture Features:** Local Binary Patterns")
        st.write("**Image Dimensions:** 128 × 128")

    with st.container(border=True):

        st.markdown("### 🛠️ Technologies Used")

        st.write("- Python")
        st.write("- Streamlit")
        st.write("- OpenCV")
        st.write("- Scikit-learn")
        st.write("- NumPy")
        st.write("- Scikit-image")
        st.write("- Joblib")

    st.warning(
        "This application provides machine learning predictions "
        "for educational and research purposes. It does not replace "
        "professional agricultural diagnosis."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown("""
<div class="footer">
    <b>🌿 CropGuard AI</b>
    <br>
    Smart Crop Pest Classification System
    <br><br>
    Built with Python · Streamlit · OpenCV · Scikit-learn
    <br>
    © 2026 CropGuard AI
</div>
""", unsafe_allow_html=True)
