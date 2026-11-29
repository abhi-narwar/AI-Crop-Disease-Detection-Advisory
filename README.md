::: {align="center"}
# 🌿 AgriCure AI

### AI-Powered Crop Disease Detection & Advisory System

**An end-to-end precision agriculture platform using MobileNetV2
Transfer Learning, confidence calibration, Out-of-Distribution (OOD)
detection, and FastAPI.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?style=for-the-badge&logo=fastapi)
![Crops](https://img.shields.io/badge/Crops-3-15803D?style=for-the-badge)
![Classes](https://img.shields.io/badge/Classes-15-2563EB?style=for-the-badge)

[Overview](#-overview) • [Features](#-key-features) •
[Architecture](#-system-architecture) •
[Performance](#-model-performance) • [Dataset](#-dataset-pipeline) •
[API](#-api-reference) • [Setup](#-installation-and-quick-start) •
[Structure](#-project-structure)
:::

------------------------------------------------------------------------

## 📌 Overview

**AgriCure AI** is an AI-based crop disease detection and advisory
application. It analyzes a photograph of a plant leaf, predicts the most
likely condition using a trained **MobileNetV2** image-classification
model, and presents structured agricultural guidance.

The current implementation supports three crops:

-   **Bell Pepper**
-   **Potato**
-   **Tomato**

Across these crops, the model recognizes **15 disease and healthy
classes**. The application includes image validation, leaf/OOD checks,
calibrated prediction scores, a Top-3 prediction view, and an advisory
module.

> **Project purpose:** Provide preliminary, educational decision support
> for crop-leaf image analysis. Predictions are not a substitute for
> field inspection, laboratory diagnosis, or advice from a qualified
> agricultural expert.

## ✨ Key Features

-   **Multi-crop disease classification:** Supports Bell Pepper, Potato,
    and Tomato across 15 classes.
-   **MobileNetV2 transfer learning:** Uses an ImageNet-pretrained
    MobileNetV2 backbone with a custom classification head.
-   **Two-phase training:** Frozen-backbone feature training followed by
    selective fine-tuning.
-   **Dataset cleaning:** Invalid-file filtering, duplicate detection,
    image normalization, and stratified dataset splitting.
-   **Confidence calibration:** Applies validation-set temperature
    scaling to calibrate model probabilities.
-   **OOD and leaf-input checks:** Uses image variation, foliage-related
    signals, and embedding-space checks to identify unsuitable inputs.
-   **Top-3 predictions:** Shows the three highest-scoring candidate
    classes.
-   **Agricultural advisory:** Provides symptoms, prevention, management
    guidance, and expert-escalation information.
-   **Interactive web dashboard:** Includes Diagnostics, Encyclopedia,
    Model Metrics, and Dataset Explorer tabs.
-   **REST API:** Exposes prediction, health, class, advisory,
    model-information, and dataset-statistics endpoints.
-   **Input safeguards:** Enforces upload-size and image-format checks
    before inference.

## 🌱 Supported Crops and Classes

  -----------------------------------------------------------------------
  Crop                                Supported classes
  ----------------------------------- -----------------------------------
  **Bell Pepper**                     Bacterial Spot, Healthy

  **Potato**                          Early Blight, Late Blight, Healthy

  **Tomato**                          Bacterial Spot, Early Blight, Late
                                      Blight, Leaf Mold, Septoria Leaf
                                      Spot, Two-Spotted Spider Mites,
                                      Target Spot, Yellow Leaf Curl
                                      Virus, Tomato Mosaic Virus, Healthy
  -----------------------------------------------------------------------

**Total: 3 crops and 15 classes.**

## 🏗 System Architecture

``` mermaid
flowchart TD
    A[User uploads or captures a leaf image] --> B[Image validation]
    B --> C[Preprocessing: EXIF, RGB, resize to 224x224]
    C --> D[Botanical leaf and OOD checks]
    D -->|Rejected input| E[Return validation / OOD response]
    D -->|Accepted input| F[MobileNetV2 inference]
    F --> G[Temperature-scaled probabilities]
    G --> H[Top-3 class predictions]
    H --> I[Agricultural advisory lookup]
    I --> J[FastAPI JSON response and web dashboard]
```

### Model architecture

The model described in this project uses the following stages:

  Stage                 Configuration
  --------------------- -----------------------------------------------------------
  Input                 `224 × 224 × 3` RGB image
  Backbone              MobileNetV2 with ImageNet weights and `include_top=False`
  Pooling               Global Average Pooling 2D
  Normalization         Batch Normalization
  Regularization        Dropout
  Classification head   Dense layer with 256 units and ReLU
  Output                Dense layer with 15 units and Softmax

The project documentation reports approximately **2,594,895 parameters**
and a model file size of approximately **10.26 MB**.

## 📊 Model Performance

The project evaluation report documents the following results on a
held-out test split of **3,091 images**:

  Metric                  Reported result
  --------------------- -----------------
  Top-1 test accuracy          **94.44%**
  Top-3 test accuracy          **99.58%**
  Macro precision              **0.9414**
  Macro recall                 **0.9483**
  Macro F1-score               **0.9431**
  Weighted precision           **0.9479**
  Weighted recall              **0.9444**
  Weighted F1-score            **0.9444**

### Confidence calibration

The documented implementation uses **Temperature Scaling** with
`T = 1.193`.

  Test calibration metric              Before        After
  ---------------------------------- -------- ------------
  Expected Calibration Error (ECE)     0.0149   **0.0086**
  Negative Log-Likelihood (NLL)        0.1757   **0.1688**

The report states that temperature scaling did not change the Top-1
predicted classes.

> **Important:** These are the metrics reported by the project's
> evaluation artifacts/documentation. They describe performance on the
> documented PlantVillage test split; they do not guarantee the same
> accuracy on photographs taken in real farms or under different
> lighting, camera, and background conditions. Re-run the evaluation
> scripts to reproduce and verify the figures before making formal
> claims.

## 🗂 Dataset Pipeline

The documented dataset pipeline keeps the raw dataset unchanged and
writes cleaned images into the processed dataset directories.

### Dataset summary

  Stage                                     Images
  --------------------------------------- --------
  Raw images                                20,639
  Invalid files and duplicates excluded         15
  Clean unique images                       20,624
  Training split                            14,438
  Validation split                           3,095
  Test split                                 3,091

### Split distribution

  Crop            Classes   Clean images        Train   Validation        Test
  ------------- --------- -------------- ------------ ------------ -----------
  Bell Pepper           2          2,475        1,733          372         370
  Potato                3          2,152        1,506          323         323
  Tomato               10         15,997       11,199        2,400       2,398
  **Total**        **15**     **20,624**   **14,438**    **3,095**   **3,091**

The documented split strategy is **70% training, 15% validation, and 15%
testing**. The pipeline includes duplicate checks and specimen-aware
grouping intended to reduce cross-split leakage.

### Dataset pipeline steps

1.  Inspect the raw class folders and image files.
2.  Detect invalid images and duplicates.
3.  Normalize image orientation and convert images to RGB.
4.  Resize processed images to `224 × 224`.
5.  Create train, validation, and test splits.
6.  Verify split manifests and check for overlap.

## 🖥️ Web Dashboard

The frontend is documented as a four-tab application:

1.  **Diagnostics**
    -   Upload or drag-and-drop a leaf image.
    -   Capture an image using a supported camera.
    -   View Top-3 predictions and confidence scores.
    -   Read the corresponding advisory.
    -   Print or save an HTML advisory report.
2.  **Encyclopedia**
    -   Search and filter the supported crop conditions.
    -   View disease and healthy-class reference information.
3.  **Model Metrics**
    -   View model performance metrics.
    -   View training and validation curves.
    -   Inspect the confusion matrix and per-class metrics.
4.  **Dataset Explorer**
    -   View raw and cleaned image counts.
    -   Inspect train, validation, and test split statistics.

## 🔌 API Reference

When the backend is running, interactive API documentation is available
at:

-   Swagger UI: `http://127.0.0.1:8000/docs`
-   ReDoc: `http://127.0.0.1:8000/redoc`

  Method   Endpoint           Description
  -------- ------------------ -----------------------------------------------
  `GET`    `/`                Serves the web application
  `GET`    `/health`          Backend health and model readiness
  `GET`    `/classes`         Supported crops and class metadata
  `POST`   `/predict`         Predicts the condition from an uploaded image
  `GET`    `/advisories`      Returns advisory profiles
  `GET`    `/model-info`      Returns model specifications and metrics
  `GET`    `/dataset-stats`   Returns dataset and split statistics

### Example prediction request

``` bash
curl -X POST "http://127.0.0.1:8000/predict?top_k=3&reject_ood=true" ^
  -F "file=@path/to/leaf_sample.jpg"
```

The prediction endpoint is documented to accept JPG, PNG, WEBP, and BMP
images, with a maximum upload size of 15 MB.

### Example response shape

``` json
{
  "status": "success",
  "filename": "leaf_sample.jpg",
  "crop": "Tomato",
  "disease": "Early Blight",
  "confidence_percent": 97.42,
  "calibrated": true,
  "top_predictions": [
    {
      "class_name": "Tomato_Early_blight",
      "confidence_percent": 97.42
    }
  ],
  "advisory": {
    "visible_symptoms": [],
    "prevention_measures": [],
    "management_recommendations": [],
    "disclaimer": "..."
  }
}
```

*The values above illustrate the documented response structure; actual
predictions depend on the uploaded image.*

## 🚀 Installation and Quick Start

### Prerequisites

-   Windows, macOS, or Linux
-   Python version compatible with the installed TensorFlow/Keras
    dependencies
-   Project dependencies from `requirements.txt`
-   Trained model and calibration artifacts in `saved_models/`

### 1. Clone the repository

``` bash
git clone https://github.com/abhi-narwar/AI-Crop-Disease-Detection-Advisory.git
cd AI-Crop-Disease-Detection-Advisory
```

### 2. Install dependencies

If you are using your existing Conda environment, activate it and
install the project requirements:

``` bash
conda activate myenv
python -m pip install -r requirements.txt
```

Alternatively, use the Python executable from the environment directly:

``` bash
D:\Anaconda\envs\myenv\python.exe -m pip install -r requirements.txt
```

### 3. Start the backend

From the project root directory, run:

``` bash
D:\Anaconda\envs\myenv\python.exe -m backend.main
```

If your Conda environment is activated, you can also run:

``` bash
python -m backend.main
```

### 4. Open the application

-   Web application: `http://127.0.0.1:8000`
-   Swagger API docs: `http://127.0.0.1:8000/docs`

Keep the terminal running while using the application.

## 🧪 Optional: Training, Evaluation, and Tests

The repository documentation lists these developer commands. Run them
from the project root using the same Python environment in which the
dependencies are installed.

``` bash
# 1. Verify the existing dataset without modifying it
python dataset/prepare_dataset.py --verify-only

# 2. Run dataset cleaning, preprocessing, and splitting
python dataset/prepare_dataset.py

# 3. Check model configuration without training
python model/train.py --dry-run

# 4. Train the MobileNetV2 model
python model/train.py

# 5. Fit calibration and OOD artifacts
python model/calibrate.py --verify-test

# 6. Evaluate the model on the held-out test split
python model/evaluate.py

# 7. Validate disease-advisory class alignment
python backend/disease_advisory.py

# 8. Run API and integration tests
python -m unittest tests/test_api.py -v
```

**Notebook note:** The documented Colab notebook defaults to
`RETRAIN_MODEL = False`. Set it to `True` only when you intentionally
want to retrain the model.

## 📁 Project Structure

``` text
AI-Crop-Disease-Detection-Advisory/
│
├── backend/
│   ├── main.py
│   ├── config.py
│   ├── schemas.py
│   ├── utils.py
│   ├── disease_advisory.py
│   └── advisory.json
│
├── dataset/
│   ├── dataset_inspect.py
│   ├── dataset_cleaning.py
│   ├── preprocess_image.py
│   ├── split_dataset.py
│   ├── prepare_dataset.py
│   ├── raw/
│   ├── processed/
│   └── splits/
│
├── model/
│   ├── model.py
│   ├── model_config.json
│   ├── train.py
│   ├── calibrate.py
│   ├── evaluate.py
│   └── weights/
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── app.js
│
├── saved_models/
│   ├── crop_disease_mobilenetv2.h5
│   ├── class_names.json
│   ├── model_config.json
│   ├── evaluation_metrics.json
│   ├── ood_calibration.json
│   ├── ood_features.npz
│   └── training_history.csv
│
├── evaluation/
│   ├── evaluation_report.json
│   ├── per_class_metrics.csv
│   ├── confusion_matrix.csv
│   ├── misclassification_pairs.csv
│   ├── test_predictions.csv
│   ├── confusion_matrix_heatmap.png
│   └── per_class_f1_chart.png
│
├── notebooks/
│   └── train_mobilenetv2_colab.ipynb
│
├── tests/
│   └── test_api.py
│
├── requirements.txt
└── README.md
```

*The tree summarizes the documented repository layout. Some generated
files or dataset folders may be excluded from Git or absent from a fresh
clone.*

## 🔐 Safety and Responsible Use

-   The system is intended for preliminary decision support and
    educational use.
-   A model prediction is not a confirmed plant-disease diagnosis.
-   Do not apply pesticides or other crop-protection chemicals solely on
    the basis of an AI prediction.
-   Follow product labels and local regulations, and consult a qualified
    agronomist or agricultural extension officer before treatment.
-   Real-world performance can differ from performance on the
    PlantVillage test dataset.

## 🔭 Future Scope

Potential future improvements include:

-   Expanding support to additional crops and disease classes.
-   Adding multilingual advisory content.
-   Integrating weather information for contextual guidance.
-   Adding prediction history for users.
-   Deploying the application to a cloud platform.
-   Evaluating the model on independently collected field images.

## 👨‍💻 Author

**Abhishek Narwar**

B.Tech -- Computer Science and Engineering (AI/ML & IoT)\
GLA University, Mathura

-   GitHub: [abhi-narwar](https://github.com/abhi-narwar)
-   LinkedIn: [Abhishek
    Narwar](https://www.linkedin.com/in/abhishek-narwar-a4815428a/)

------------------------------------------------------------------------

::: {align="center"}
**AgriCure AI --- Making crop-health insights more accessible through
AI.** 🌱
:::
