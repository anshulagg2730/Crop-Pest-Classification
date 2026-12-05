import os
import gdown
import joblib
import cv2
import numpy as np
import streamlit as st

from skimage.feature import hog, local_binary_pattern

MODEL_PATH = "best_crop_pest_model_100.joblib"
FILE_ID = "1tibV7tQM_jRodF7mYIsnnxnYeWCoAcwl"



@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        url = f"https://drive.google.com/uc?id={FILE_ID}"
        output = gdown.download(url, MODEL_PATH, quiet=False)

        if output is None or not os.path.exists(MODEL_PATH):
            raise RuntimeError("Model download failed.")

    try:
        print("MODEL LOADING STARTED", flush=True)
        model = joblib.load(MODEL_PATH)
        print("MODEL LOADED SUCCESSFULLY", flush=True)
        return model
    except Exception as e:
        raise RuntimeError(f"Model loading failed: {e}")


IMAGE_SIZE = (128, 128)

def extract_features(image):
    # Resize image
    image = cv2.resize(image, IMAGE_SIZE)

    # HSV Colour Histogram
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    colour = cv2.calcHist(
        [hsv], [0, 1, 2], None,
        [8, 8, 8],
        [0, 180, 0, 256, 0, 256]
    )

    colour = cv2.normalize(colour, colour).flatten()

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # HOG Features
    hog_f = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm='L2-Hys'
    )

    # LBP Features
    lbp = local_binary_pattern(
        gray,
        P=8,
        R=1,
        method='uniform'
    )

    lbp_hist, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(0, 11),
        range=(0, 10)
    )

    lbp_hist = lbp_hist.astype('float32')
    lbp_hist /= lbp_hist.sum() + 1e-7

    # Combine all features
    features = np.concatenate([
        colour,
        hog_f,
        lbp_hist
    ]).astype('float32')

    return features.reshape(1, -1)


def predict_pest(image):
    model = load_model()
    image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    features = extract_features(image)
    return model.predict(features)[0]
