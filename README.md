# 🌱 CropGuard AI — Intelligent Crop Pest Detection & Classification

**An AI-powered agricultural solution for crop pest recognition using Machine Learning and Computer Vision.**

[![Live Demo](https://img.shields.io/badge/🚀_Live_Demo-Launch_CropGuard_AI-2E8B57?style=for-the-badge)](https://cropguard-ml.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge&logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine_Learning-Scikit--learn-orange?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Framework-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Status](https://img.shields.io/badge/Status-Deployed-success?style=for-the-badge)

---

## 🌿 Overview

**CropGuard AI** is an image-based crop pest classification application developed using Machine Learning and Computer Vision.

The system analyzes uploaded crop pest images and predicts their corresponding pest categories using extracted visual features and a trained classification model.

The goal is to explore how AI-driven image analysis can support agricultural pest recognition and contribute to smarter crop monitoring.

## ✨ Key Features

- **Image-Based Classification:** Upload a crop pest image for prediction.
- **Machine Learning:** Uses a trained Random Forest classification model.
- **Feature Extraction:** Combines HSV color histograms, HOG, and LBP features.
- **Prediction Results:** Displays the predicted pest category.
- **Interactive Interface:** Simple and user-friendly Streamlit application.
- **Web Deployment:** Accessible through the live application.

## 🧠 Machine Learning Approach

CropGuard AI follows a machine learning pipeline that converts input images into numerical features before classification.

### Image Preprocessing

- Resizing images to **128 × 128** pixels.
- Extracting HSV color histogram features.
- Extracting Histogram of Oriented Gradients (HOG).
- Extracting Local Binary Pattern (LBP) features.
- Combining extracted features for model training and prediction.

### Model Comparison

The following models were evaluated during experimentation:

| Model | Weighted F1-Score |
|---|---:|
| Random Forest | **32.61%** |
| Support Vector Machine (SVM) | 31.52% |
| K-Nearest Neighbors (KNN) | 28.43% |
| Decision Tree | 8.63% |

**Selected Model:** Random Forest

Random Forest achieved the highest weighted F1-score among the evaluated models and was selected for the application.

## ⚙️ System Workflow

```mermaid
flowchart TD
    A["Upload Crop Pest Image"] --> B["Image Preprocessing"]
    B --> C["Feature Extraction"]
    C --> D["Trained ML Model"]
    D --> E["Pest Classification"]
    E --> F["Display Prediction"]
```

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Image Processing | OpenCV, Scikit-image |
| Data Processing | NumPy, Pandas |
| Web Framework | Streamlit |
| Model Storage | Joblib |
| Development | Jupyter Notebook, VS Code |
| Deployment | Streamlit Community Cloud |

## 📂 Repository Structure

```text
CropGuard-AI-Intelligent-Crop-Pest-Classification/
│
├── backend/
│   └── predictor.py
│
├── frontend/
│   └── pest_classifier.py
│
├── Crop_Pest_Classification.ipynb
├── requirements.txt
├── metadata.json
├── model_comparison.csv
├── test_predictions.csv
└── README.md
```

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/anshulagg2730/CropGuard-AI-Intelligent-Crop-Pest-Classification.git
```

### 2. Navigate to the Project Directory

```bash
cd CropGuard-AI-Intelligent-Crop-Pest-Classification
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows**
```bash
venv\Scripts\activate
```

** macOS / Linux**
```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Application

```bash
streamlit run frontend/pest_classifier.py
```

## 🌐 Live Application

Experience CropGuard AI:

**[Launch CropGuard AI](https://cropguard-ml.streamlit.app/)**

## 🔮 Future Enhancements

- Improve classification performance through additional training and model optimization.
- Expand the range of supported crop pest categories.
- Explore deep learning and CNN-based image classification.
- Introduce more detailed pest information and agricultural guidance.
- Enhance prediction reliability across different image conditions.

## ⚠️ Limitations

- Prediction quality depends on the quality and relevance of the uploaded image.
- Model performance is limited by the training data and evaluated results.
- Predictions should be treated as automated assistance, not guaranteed pest identification.

## 👨‍💻 About the Developer

**Anshul Aggarwal**  
**AI/ML Developer | B.Tech CSE (Artificial Intelligence & Machine Learning)**

I am a Computer Science and Engineering student specializing in Artificial Intelligence and Machine Learning, with an interest in building practical software solutions using machine learning, data science, and computer vision.

I enjoy exploring algorithms, developing real-world applications, and continuously improving my technical skills through hands-on projects and problem-solving.

**Connect with me:**

- GitHub: [@anshulagg2730](https://github.com/anshulagg2730)
- LinkedIn: Add your LinkedIn profile link here.

---

## ⭐ Support

If you find **CropGuard AI** interesting, consider giving this repository a ⭐ on GitHub.

Your support and feedback are appreciated!

---

<p align="center">
  <b>Built with curiosity, code, and a vision for smarter agriculture 🌱</b>
</p>
