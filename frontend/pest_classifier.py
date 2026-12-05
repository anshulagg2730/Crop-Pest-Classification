
import sys
import json
from pathlib import Path
from io import BytesIO
from datetime import datetime

import streamlit as st
import numpy as np
import cv2
from PIL import Image

# Project root
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backend.predictor import load_model, extract_features


# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="CropGuard AI | Pest Detection",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)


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
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: #102d24;
}

[data-testid="stSidebar"] * {
    color: #f1f7f3;
}

.hero {
    background: linear-gradient(120deg, #103d2e, #176747);
    padding: 38px 40px;
    border-radius: 22px;
    color: white;
    margin-bottom: 28px;
}

.hero h1 {
    color: white;
    font-size: 37px;
    font-weight: 800;
    margin-bottom: 8px;
}

.hero p {
    color: #d7eee1;
    font-size: 15px;
    margin-bottom: 0;
}

.section-title {
    color: #183d2d;
    font-size: 23px;
    font-weight: 800;
    margin: 18px 0;
}

.info-card {
    background: white;
    border: 1px solid #e2ebe5;
    border-radius: 16px;
    padding: 20px;
    min-height: 110px;
}

.info-label {
    color: #73847a;
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.info-value {
    color: #174c34;
    font-size: 23px;
    font-weight: 800;
    margin-top: 8px;
}

.result-card {
    background: #e9f6ee;
    border: 1px solid #b9dfc6;
    border-radius: 18px;
    padding: 25px;
    margin-top: 20px;
}

.result-label {
    color: #467457;
    font-size: 13px;
    font-weight: 700;
    text-transform: uppercase;
}

.result-value {
    color: #155b35;
    font-size: 32px;
    font-weight: 800;
    margin-top: 8px;
}

.upload-card {
    background: white;
    border: 1px solid #e1eae4;
    border-radius: 18px;
    padding: 24px;
}

div.stButton > button {
    background: #176747;
    color: white;
    border: none;
    border-radius: 10px;
    padding: 11px 24px;
    font-weight: 700;
    min-height: 45px;
}

div.stButton > button:hover {
    background: #104b34;
    color: white;
    border: none;
}

.stDownloadButton > button {
    border-radius: 10px;
    font-weight: 700;
}

.footer {
    text-align: center;
    color: #829087;
    font-size: 12px;
    padding: 28px 0 5px;
}

hr {
    border-color: #e4ece6;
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

    st.markdown("### Navigation")
    st.markdown("🏠  **Dashboard**")
    st.markdown("🔬  Pest Classification")
    st.markdown("📊  Prediction Analysis")

    st.divider()

    st.markdown("### Model Information")
    st.write("**Algorithm:** Random Forest")
    st.write("**Number of Trees:** 100")
    st.write("**Features:** HSV + HOG + LBP")
    st.write("**Image Size:** 128 × 128")

    st.divider()

    st.markdown("### Supported Formats")
    st.write("JPG · JPEG · PNG")

    st.caption("AI-based crop pest image classification")


# --------------------------------------------------
# HERO SECTION
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <h1>🌿 CropGuard AI</h1>
    <p>
        Smart Crop Pest Classification System
        <br>
        Upload a pest image and let machine learning
        identify its predicted category.
    </p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# TOP INFORMATION CARDS
# --------------------------------------------------

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
    <div class="info-card">
        <div class="info-label">AI Algorithm</div>
        <div class="info-value">Random Forest</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="info-card">
        <div class="info-label">Decision Trees</div>
        <div class="info-value">100 Trees</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="info-card">
        <div class="info-label">Feature Extraction</div>
        <div class="info-value">HSV + HOG + LBP</div>
    </div>
    """, unsafe_allow_html=True)


# --------------------------------------------------
# IMAGE UPLOAD
# --------------------------------------------------

st.markdown(
    '<div class="section-title">🔬 Analyze Your Crop Image</div>',
    unsafe_allow_html=True
)

left, right = st.columns([1.15, 0.85], gap="large")

with left:
    st.markdown('<div class="upload-card">', unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload a crop pest image",
        type=["jpg", "jpeg", "png"],
        help="Select a clear image of the pest."
    )

    st.caption("For better results, upload a clear and focused pest image.")

    if uploaded_file:
        if uploaded_file.size > 20 * 1024 * 1024:
            st.error("Image size must be below 20 MB.")
            uploaded_file = None

    st.markdown('</div>', unsafe_allow_html=True)

with right:
    st.markdown('<div class="upload-card">', unsafe_allow_html=True)
    st.markdown("### 📌 How it works")
    st.write("**01. Upload** — Select an image of a crop pest.")
    st.write("**02. Extract** — HSV, HOG and LBP features are extracted.")
    st.write("**03. Predict** — Random Forest classifies the image.")
    st.write("**04. Results** — View the predicted category and scores.")
    st.markdown('</div>', unsafe_allow_html=True)


# --------------------------------------------------
# IMAGE PREVIEW AND PREDICTION
# --------------------------------------------------

if uploaded_file:

    try:
        image = Image.open(BytesIO(uploaded_file.getvalue())).convert("RGB")

        st.markdown(
            '<div class="section-title">🖼️ Image Preview</div>',
            unsafe_allow_html=True
        )

        preview_col, detail_col = st.columns([1, 1])

        with preview_col:
            st.image(
                image,
                caption="Uploaded Crop Pest Image",
                use_container_width=True
            )

        with detail_col:
            st.markdown("### Image Details")
            st.write(f"**Filename:** {uploaded_file.name}")
            st.write(f"**Dimensions:** {image.width} × {image.height}")
            st.write(f"**Format:** {image.format or 'Image'}")
            st.write(f"**File size:** {uploaded_file.size / 1024:.2f} KB")

        st.divider()

        predict_col, clear_col = st.columns([1, 1])

        with predict_col:
            predict_clicked = st.button(
                "🔍 Predict Pest",
                use_container_width=True
            )

        with clear_col:
            clear_clicked = st.button(
                "↻ Clear Result",
                use_container_width=True
            )

        if clear_clicked:
            st.session_state.pop("crop_prediction", None)
            st.rerun()

        if predict_clicked:

            with st.spinner("AI is analyzing your image..."):

                try:
                    # Convert RGB to BGR, matching training pipeline
                    image_array = np.array(image)
                    image_bgr = cv2.cvtColor(
                        image_array,
                        cv2.COLOR_RGB2BGR
                    )

                    # Extract trained features
                    features = extract_features(image_bgr)

                    # Load cached model
                    model = load_model()

                    # Prediction
                    prediction = model.predict(features)[0]

                    # Probability scores, when supported
                    probabilities = None
                    top_predictions = []

                    if hasattr(model, "predict_proba"):
                        probabilities = model.predict_proba(features)[0]
                        classes = model.classes_

                        top_indices = np.argsort(probabilities)[::-1][:3]

                        for idx in top_indices:
                            top_predictions.append({
                                "category": str(classes[idx]),
                                "probability": float(probabilities[idx])
                            })

                    confidence = None

                    if probabilities is not None:
                        matching = np.where(
                            model.classes_ == prediction
                        )[0]

                        if len(matching) > 0:
                            confidence = float(
                                probabilities[matching[0]] * 100
                            )

                    st.session_state["crop_prediction"] = {
                        "prediction": str(prediction),
                        "confidence": confidence,
                        "top_predictions": top_predictions,
                        "filename": uploaded_file.name,
                        "timestamp": datetime.now().strftime(
                            "%d-%m-%Y %H:%M:%S"
                        )
                    }

                except Exception as e:
                    st.error(f"Prediction failed: {str(e)}")


        # --------------------------------------------------
        # DISPLAY RESULTS
        # --------------------------------------------------

        result = st.session_state.get("crop_prediction")

        if result and result["filename"] == uploaded_file.name:

            st.markdown(
                '<div class="section-title">📊 Prediction Results</div>',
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
                    "Model Confidence (uncalibrated)",
                    f'{result["confidence"]:.2f}%'
                )

            if result["top_predictions"]:
                st.markdown("### 🏆 Top Predictions")

                for item in result["top_predictions"]:
                    category = item["category"]
                    score = item["probability"]

                    st.write(
                        f"**Category {category}** — {score * 100:.2f}%"
                    )

                    st.progress(min(max(score, 0.0), 1.0))

            st.caption(
                "Note: Prediction scores are model probabilities, "
                "not guaranteed real-world accuracy."
            )

            # Downloadable report
            report = {
                "project": "CropGuard AI",
                "predicted_category": result["prediction"],
                "confidence_percent": result["confidence"],
                "top_predictions": result["top_predictions"],
                "image_filename": result["filename"],
                "prediction_time": result["timestamp"],
                "algorithm": "Random Forest",
                "number_of_trees": 100,
                "features": ["HSV", "HOG", "LBP"]
            }

            st.download_button(
                "⬇️ Download Prediction Report",
                data=json.dumps(report, indent=4),
                file_name="crop_pest_prediction_report.json",
                mime="application/json",
                use_container_width=True
            )

    except Exception as e:
        st.error(f"Unable to process image: {str(e)}")


else:
    st.info("👆 Upload a crop pest image to begin classification.")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown("""
<div class="footer">
    <b>CropGuard AI</b> · Machine Learning Based Agricultural Pest Detection
    <br><br>
    Built with Python · OpenCV · Scikit-learn · Streamlit
</div>
""", unsafe_allow_html=True)
