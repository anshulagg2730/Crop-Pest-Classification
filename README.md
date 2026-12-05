# 🌱 CropGuard AI — Intelligent Crop Pest Detection & Classification

\<p align="center">
&#x20; \<strong>AI-Powered Agricultural Pest Recognition Using Machine Learning & Computer Vision\</strong>
\</p>

\<p align="center">
&#x20; \<a href="[https://cropguard-ml.streamlit.app/](https://cropguard-ml.streamlit.app/)">
&#x20;   \<img src="[https://img.shields.io/badge/🚀\_LIVE_DEMO-Launch_CropGuard-2E8B57?style=for-the-badge](https://img.shields.io/badge/🚀_LIVE_DEMO-Launch_CropGuard-2E8B57?style=for-the-badge)" alt="Live Demo">
&#x20; \</a>
&#x20; \<img src="[https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge&logo=python&logoColor=white](https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge\&logo=python\&logoColor=white)" alt="Python">
&#x20; \<img src="[https://img.shields.io/badge/ML-Scikit--learn-orange?style=for-the-badge](https://img.shields.io/badge/ML-Scikit--learn-orange?style=for-the-badge)" alt="Machine Learning">
&#x20; \<img src="[https://img.shields.io/badge/Framework-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white](https://img.shields.io/badge/Framework-Streamlit-FF4B4B?style=for-the-badge\&logo=streamlit\&logoColor=white)" alt="Streamlit">
&#x20; \<img src="[https://img.shields.io/badge/Status-Deployed-success?style=for-the-badge](https://img.shields.io/badge/Status-Deployed-success?style=for-the-badge)" alt="Deployment">
\</p>

---

## 🌿 About the Project

**CropGuard AI** is an image-based crop pest classification system developed using Machine Learning and Computer Vision techniques.

The project aims to identify and classify agricultural pests from uploaded images by extracting meaningful visual information such as color, texture, and shape-related features.

By combining image processing with machine learning algorithms, CropGuard AI demonstrates how artificial intelligence can be applied to agricultural monitoring and automated pest recognition.

🔗 **Live Application:** [Launch CropGuard AI](https://cropguard-ml.streamlit.app/)

## 🎯 Project Objectives

- Build an automated image-based crop pest classification system.
- Apply image preprocessing and feature extraction techniques.
- Train and evaluate multiple machine learning algorithms.
- Compare model performance using classification metrics.
- Select the best-performing model based on evaluation results.
- Deploy the trained model through an interactive web application.

## ✨ Key Features

| Feature             | Description                                   |
| ------------------- | --------------------------------------------- |
| 🖼️ Image Upload    | Upload crop pest images for classification    |
| 🔍 Image Processing | Extract visual information from images        |
| 🎨 Color Analysis   | Represent color patterns using HSV histograms |
| 📐 Shape Features   | Extract structural information using HOG      |
| 🧩 Texture Analysis | Capture texture patterns using LBP            |
| 🧠 ML Prediction    | Classify pest images using the trained model  |
| 📊 Model Comparison | Evaluate multiple machine learning algorithms |
| 🌐 Live Application | Access the deployed Streamlit application     |

## 🧠 Machine Learning Models

Four machine learning algorithms were evaluated:

| Algorithm                    | Weighted F1-Score |
| ---------------------------- | ----------------: |
| Random Forest                |        **32.61%** |
| Support Vector Machine (SVM) |            31.52% |
| K-Nearest Neighbors (KNN)    |            28.43% |
| Decision Tree                |             8.63% |

### 🏆 Best Performing Model: Random Forest

Random Forest achieved the highest weighted F1-score of **32.61%** among the four evaluated algorithms and was selected as the final model.

The comparison demonstrates the importance of evaluating different algorithms before selecting a classification model.

*Note: These values represent the recorded model comparison results for this project.*

## 🔬 Image Processing & Feature Extraction

CropGuard AI uses handcrafted image features to represent different visual characteristics of pest images.

### 1. Image Preprocessing

- Resize input images to 128 × 128 pixels.
- Convert image color spaces where required.
- Prepare images for consistent feature extraction.

### 2. HSV Color Histogram

- Extract color distribution information.
- Represent visual color characteristics of pest images.

### 3. Histogram of Oriented Gradients (HOG)

- Extract edge and gradient information.
- Capture structural and shape-related characteristics.

### 4. Local Binary Patterns (LBP)

- Extract local texture information.
- Represent surface patterns and texture variations.

### 5. Feature Combination

The extracted HSV, HOG, and LBP features are combined into a single feature vector and passed to the trained classification model.

## 🔄 System Workflow

```mermaid
flowchart TD
    A["Upload Pest Image"] --> B["Image Preprocessing"]
    B --> C["Resize to 128 × 128"]
    C --> D["Feature Extraction"]
    D --> E["HSV Histogram"]
    D --> F["HOG Features"]
    D --> G["LBP Features"]
    E --> H["Feature Combination"]
    F --> H
    G --> H
    H --> I["Trained Random Forest Model"]
    I --> J["Pest Classification"]
    J --> K["Display Prediction"]
```

## 📊 Model Evaluation & Findings

The evaluated algorithms were compared using their weighted F1-scores.

### Key Observations

- Random Forest achieved the highest weighted F1-score.
- SVM showed comparable performance.
- KNN recorded a lower weighted F1-score than Random Forest and SVM.
- Decision Tree recorded the lowest weighted F1-score.
- Random Forest was selected based on the comparative evaluation.

## 🏗️ Project Architecture

```text
CropGuard-AI-Intelligent-Crop-Pest-Classification/
│
├── backend/
│   ├── __init__.py
│   └── predictor.py
│
├── frontend/
│   ├── __init__.py
│   └── pest_classifier.py
│
├── Crop_Pest_Classification.ipynb
├── README.md
├── requirements.txt
├── metadata.json
├── model_comparison.csv
└── test_predictions.csv
```

### Project Components

| File / Directory                 | Description                                      |
| -------------------------------- | ------------------------------------------------ |
| `backend/`                       | Backend prediction functionality                 |
| `frontend/`                      | Streamlit user interface                         |
| `predictor.py`                   | Model loading, feature extraction and prediction |
| `pest_classifier.py`             | Main Streamlit application                       |
| `Crop_Pest_Classification.ipynb` | Model development and experimentation            |
| `requirements.txt`               | Project dependencies                             |
| `metadata.json`                  | Model-related metadata                           |
| `model_comparison.csv`           | Model evaluation results                         |
| `test_predictions.csv`           | Saved test predictions                           |

## 🛠️ Technology Stack

| Category                | Technologies                   |
| ----------------------- | ------------------------------ |
| Programming Language    | Python                         |
| Machine Learning        | Scikit-learn                   |
| Image Processing        | OpenCV                         |
| Feature Extraction      | HOG, LBP, HSV Histogram        |
| Numerical Computing     | NumPy                          |
| Data Processing         | Pandas                         |
| Model Serialization     | Joblib                         |
| Web Framework           | Streamlit                      |
| Development Environment | Google Colab, Jupyter Notebook |
| Version Control         | Git & GitHub                   |
| Deployment              | Streamlit Community Cloud      |

## 🚀 Installation & Setup

Follow these instructions to run CropGuard AI locally.

### Prerequisites

- Python 3.x
- Git
- pip
- Internet connection for downloading the trained model if required

### Step 1: Clone the Repository

```bash
git clone https://github.com/anshulagg2730/CropGuard-AI-Intelligent-Crop-Pest-Classification.git
```

### Step 2: Navigate to the Project

```bash
cd CropGuard-AI-Intelligent-Crop-Pest-Classification
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

Activate the environment:

**Windows**

```bash
venv\Scripts\activate
```

**macOS / Linux**

```bash
source venv/bin/activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Launch the Application

```bash
streamlit run frontend/pest_classifier.py
```

The application will be available at the local Streamlit address displayed in the terminal.

## 🌐 Live Deployment

CropGuard AI is deployed using **Streamlit Community Cloud**.

\<p align="center">   \<a href="[https://cropguard-ml.streamlit.app/](https://cropguard-ml.streamlit.app/)">     \<img src="[https://img.shields.io/badge/OPEN_LIVE_APPLICATION-CropGuard_AI-2E8B57?style=for-the-badge&logo=streamlit&logoColor=white](https://img.shields.io/badge/OPEN_LIVE_APPLICATION-CropGuard_AI-2E8B57?style=for-the-badge\&logo=streamlit\&logoColor=white)" alt="Open Live Application">   \</a> \</p>

**Try it here:** [https://cropguard-ml.streamlit.app/](https://cropguard-ml.streamlit.app/)

## 🔮 Future Scope

Potential improvements include:

- Improve classification performance through model optimization and feature engineering.
- Explore deep learning and convolutional neural networks.
- Expand the dataset with additional pest categories.
- Add prediction confidence and more detailed prediction insights.
- Optimize model size and inference speed.
- Explore mobile-friendly agricultural applications.
- Integrate expert-verified pest management recommendations.

## ⚠️ Limitations

- Classification performance depends on dataset quality and diversity.
- Visually similar pest categories can be challenging to distinguish.
- The system is an experimental machine learning application, not a replacement for expert agricultural diagnosis.
- Predictions should be treated as automated assistance rather than guaranteed identification.

## 👨‍💻 Author

**Anshul Aggarwal**

B.Tech — Computer Science & Engineering
Specialization: Artificial Intelligence & Machine Learning

\<p>   \<a href="[https://github.com/anshulagg2730](https://github.com/anshulagg2730)">     \<img src="[https://img.shields.io/badge/GitHub-Anshul_Aggarwal-181717?style=for-the-badge&logo=github](https://img.shields.io/badge/GitHub-Anshul_Aggarwal-181717?style=for-the-badge\&logo=github)" alt="GitHub Profile">   \</a> \</p>

## ⭐ Support

If you find CropGuard AI interesting, consider giving this repository a ⭐ on GitHub.

Your support and feedback are appreciated!

---

\<p align="center">
&#x20; \<strong>🌱 CropGuard AI — Smarter Pest Classification for Smarter Agriculture.\</strong>
\</p>

\<p align="center">
&#x20; Built with Python, Machine Learning and Computer Vision.
\</p>
