# Crop Pest Classification using Machine Learning


This project focuses on identifying agricultural insect pests from images using machine learning and image processing techniques. It extracts color, texture, and shape features from images and uses four machine learning algorithms to classify different pest categories.

## Algorithms
1. Support Vector Machine (SVM)
2. Random Forest
3. K-Nearest Neighbors (KNN)
4. Decision Tree

## Features
- Automatic installation of Python libraries in Google Colab
- Automatic download of the official IP102 dataset
- Automatic dataset folder detection
- HSV colour histogram features
- HOG texture and shape features
- Local Binary Pattern (LBP) texture features
- Training and comparison of all four required algorithms
- Accuracy, weighted precision, recall and F1-score
- Confusion matrix and classification report
- Prediction for a newly uploaded pest image
- Export of trained model and evaluation results

## How to run
1. Upload `Crop_Pest_Classification.ipynb` to Google Colab.
2. Select **Runtime → Run all**.
3. Wait for the automatic dataset download and model training to finish.
4. The notebook creates a ZIP containing the trained model and evaluation outputs at the end.

No separate manual dataset download or extraction is required. The automatic download uses the official IP102 v1.1 Google Drive folder. Since the dataset is large, download time depends on the network and Google Drive availability. If Google Drive temporarily rate-limits the download, retry the download cell later.

## Dataset
IP102 contains 75,222 images across 102 insect pest categories. The original authors provide the dataset for academic use; contact the authors for other uses. The dataset is not bundled in this source ZIP or GitHub repository because it is large and subject to the authors' usage terms.

- Official project and download instructions: https://github.com/xpwu95/IP102
- Official IP102 v1.1 Google Drive: https://drive.google.com/drive/folders/1svFSy2Da3cVMvekBwe13mzyx38XZ9xWo?usp=sharing

## Project files
```text
Crop_Pest_Classification_AI_Innovators/
├── Crop_Pest_Classification.ipynb
├── README.md
├── requirements.txt
└── .gitignore
```

## Outputs
After running the notebook, it generates:
- `best_crop_pest_model.joblib`
- `metadata.json`
- `model_comparison.csv`
- `test_predictions.csv`
- Confusion matrix and classification report
- `Crop_Pest_Classification_Results.zip`

Metrics are calculated during execution. No accuracy score is claimed before the experiment is run.

## Citation
Wu, X., Zhan, C., Lai, Y.-K., Cheng, M.-M., & Yang, J. (2019). *IP102: A Large-Scale Benchmark Dataset for Insect Pest Recognition*. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 8787–8796.
