import os
import gdown
import joblib
import cv2
import numpy as np

from skimage.feature import hog, local_binary_pattern

MODEL_PATH = "best_crop_pest_model.joblib"
FILE_ID = "12m4GtiC3ZD5RfBtAVzPaO1ltq3su3XPP"


def load_model():
    if not os.path.exists(MODEL_PATH):
        url = f"https://drive.google.com/uc?id={FILE_ID}"
        output = gdown.download(url, MODEL_PATH, quiet=False)

        if output is None or not os.path.exists(MODEL_PATH):
            raise RuntimeError("Model download failed.")

    try:
        return joblib.load(MODEL_PATH)
    except Exception as e:
        raise RuntimeError(f"Model loading failed: {e}")



def extract_features(image):
    image = cv2.resize(image, IMAGE_SIZE)
    IMAGE_SIZE = (128, 128)

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    colour = cv2.calcHist(
        [hsv], [0, 1, 2], None,
        [8, 8, 8], [0, 180, 0, 256, 0, 256]
    )
    colour = cv2.normalize(colour, colour).flatten()

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    hog_f = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm='L2-Hys'
    )

    lbp = local_binary_pattern(
        gray, P=8, R=1, method='uniform'
    )

    lbp_hist, _ = np.histogram(
        lbp.ravel(), bins=np.arange(0, 11), range=(0, 10)
    )
    lbp_hist = lbp_hist.astype('float32')
    lbp_hist /= lbp_hist.sum() + 1e-7

    return np.concatenate(
        [colour, hog_f, lbp_hist]
    ).astype('float32')


def predict_pest(image):
    model = load_model()
    image = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    features = extract_features(image)
    return model.predict(features)[0]
