import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st
import numpy as np
from PIL import Image
from backend.predictor import predict_pest
st.set_page_config(
    page_title="Crop Pest Classification",
    page_icon="🌿",
    layout="wide"
)

st.title("🌿 Crop Pest Classification")
st.write("Machine Learning Based Agricultural Pest Detection")

st.subheader("Upload Pest Image")

uploaded_file = st.file_uploader(
    "Choose a crop pest image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", width=400)

    if st.button("Predict Pest"):
        with st.spinner("Analyzing image..."):
            try:
                prediction = predict_pest(np.array(image))
                st.success(f"Predicted Pest Category: {prediction}")
            except Exception as e:
                st.error(f"Prediction failed: {e}")
