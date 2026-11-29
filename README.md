<div align="center">

# 🌿 AgriCure AI — Crop Disease Detection & Advisory System

**An end-to-end Precision Agriculture platform powered by MobileNetV2 Transfer Learning, Temperature-Scaled Confidence Calibration, Multi-Signal Out-of-Distribution (OOD) Leaf Guarding, and FastAPI.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-%E2%89%A52.11%20%7C%20Keras%203-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-v2.1.0-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Top-1 Accuracy](https://img.shields.io/badge/Test%20Top--1%20Accuracy-94.44%25-16A34A?style=for-the-badge)](#-model-performance--visualizations)
[![Top-3 Accuracy](https://img.shields.io/badge/Test%20Top--3%20Accuracy-99.58%25-2563EB?style=for-the-badge)](#-model-performance--visualizations)
[![Classes](https://img.shields.io/badge/Crops%20%7C%20Classes-3%20%7C%2015-15803D?style=for-the-badge)](#supported-crops--15-disease-classes)

[Overview](#-overview) •
[Key Features](#-key-features) •
[Architecture](#-system-architecture) •
[Performance](#-model-performance--visualizations) •
[Dataset](#-dataset-pipeline--701515-split) •
[API Reference](#-api-reference) •
[Quick Start](#-quick-start) •
[Project Structure](#-project-structure)

</div>

---

## 📌 Overview

**AgriCure AI** bridges deep computer vision and practical agronomy to help identify plant leaf diseases quickly and responsibly. Given a leaf photograph of **Bell Pepper**, **Potato**, or **Tomato**, the system validates the image, filters out non-leaf / out-of-distribution inputs, runs calibrated `MobileNetV2` inference (`224×224×3` RGB), and returns the **Top-3 candidate diagnoses** paired with **structured, non-prescriptive agronomic guidance**—covering visible symptoms, favorable conditions, preventive measures, biological/cultural options, safe crop-protection guidance, and expert escalation triggers.

### At-a-Glance Highlights

| Metric / Component | Observed Result / Specification |
| :--- | :--- |
| **Backbone & Model Size** | `MobileNetV2` (ImageNet + custom head) • `2,594,895` params (`10.26 MB` `.h5`) |
| **Coverage** | **3 Crops** (Bell Pepper, Potato, Tomato) across **15 Disease & Healthy Classes** |
| **Dataset Hygiene** | `20,639` raw files → `20,624` clean unique `224×224` RGB (`0` cross-split leaks) |
| **Held-Out Test Accuracy** | **`94.44%` Top-1** (`2,919 / 3,091`) • **`99.58%` Top-3** • **`0.9431` Macro F1** |
| **Probability Calibration** | Temperature Scaling (`T = 1.193`) reduced Test ECE from `0.0149` → **`0.0086`** |
| **OOD / Non-Leaf Guard** | `0` false rejections across all `3,091` real test leaves; rejects blank/non-plant inputs (`HTTP 422`) |
| **Web Stack** | FastAPI + Uvicorn + Pydantic v2 + Zero-build Vanilla HTML5/CSS3/JS UI |

---

## ✨ Key Features

- **🧠 Two-Phase MobileNetV2 Transfer Learning**: Frozen ImageNet feature extraction followed by conditional top-layer fine-tuning (`layers[100:]` with frozen `BatchNormalization`), inverse-frequency class balancing, and training-only augmentation.
- **🎯 Calibrated Confidence & Exact Rounding**: Post-hoc validation-set temperature scaling (`T = 1.193`) aligns predicted probabilities with empirical accuracy without altering Top-1 predictions, combined with largest-remainder (Hamilton) percentage rounding so class scores sum cleanly to `100.00%`.
- **🛡️ Multi-Signal Out-of-Distribution (OOD) & Botanical Leaf Guard**:
  1. **Spatial Variation Check**: Rejects blank or uniform solid images (`spatial_std < 3.0`).
  2. **Botanical Foliage Check**: Evaluates HSV yellow-green-olive foliage coverage (`[35°..170°]`) and center-weighted Excess Green Index (`ExG = 2G - R - B`).
  3. **1,280-D Embedding Geometry**: Checks cosine similarity to class centroids (`< 0.878`), regularized Mahalanobis distance (`> 12.0`), and top-64 PCA orthogonal subspace residual (`> 0.28`) in `MobileNetV2` GlobalAveragePooling2D space.
- **🌾 Curated 15-Class Agronomic Advisory Engine**: 1-to-1 validated knowledge base (`backend/advisory.json`) separating **prevention** from **post-symptom management**, highlighting low-confidence (`< 80%`) re-capture warnings, avoiding unsupported chemical dosage prescriptions, and enforcing a preliminary decision-support disclaimer.
- **🖥️ Four-Tab Interactive Web Dashboard (`AgriCure AI`)**:
  - **Diagnostics**: Drag-and-drop upload, live camera capture (`getUserMedia`), real-time Top-3 predictions, structured advisory cards, and **Print / Save HTML Advisory Report**.
  - **Encyclopedia**: Searchable, crop-filterable reference across all 15 conditions with detailed modal views.
  - **Model Metrics**: Live KPIs, HTML5 Canvas `15×15` Confusion Matrix, Training/Validation Curves, and per-class Precision/Recall/F1 table.
  - **Dataset Explorer**: Live raw vs. clean counts and 70:15:15 stratified split breakdown scanned directly from disk.
- **🔒 Hardened File Handling**: Streaming bounded uploads (`15 MB` cap → `HTTP 413`), Pillow decompression-bomb guard (`8192×8192` max), strict extension + MIME + header `verify()` validation (`HTTP 400`), and EXIF orientation + RGBA-to-RGB normalization.

---

## 🏗 System Architecture

```mermaid
flowchart LR
    U["User / Client<br/>(Upload or Camera)"] --> V["Image Guard<br/>(<=15 MB, 32..8192 px,<br/>RGB + EXIF + 224x224)"]
    V --> B["Botanical Leaf Check<br/>(Spatial Std, HSV Foliage,<br/>Center ExG)"]
    B -- "Non-Leaf / Blank" --> R422["HTTP 422 Rejected<br/>(Out-of-Distribution)"]
    B -- "Foliage Detected" --> M["MobileNetV2 Backbone<br/>(1,280-D GAP + Classifier Head)"]
    M --> G["OOD Geometry Check<br/>(Cosine, Mahalanobis,<br/>PCA Residual)"]
    G -- "Outside Leaf Manifold" --> R422
    G -- "In-Domain Leaf" --> TS["Temperature Scaling<br/>(T = 1.193 Softmax)"]
    TS --> ADV["Advisory Engine<br/>(advisory.json 1-to-1 Lookup)"]
    ADV --> RES["JSON Response / AgriCure UI<br/>(Top-3, Calibrated %, Advice, Disclaimer)"]
```

### Neural Network Architecture (`model/model.py`)

| Layer Stage | Configuration | Purpose |
| :--- | :--- | :--- |
| **Input** | `(224, 224, 3)` float32 scaled to `[-1.0, +1.0]` | Matches `mobilenet_v2.preprocess_input` |
| **Backbone** | `MobileNetV2(include_top=False, weights="imagenet")` | Lightweight depthwise-separable CNN feature extractor |
| **Pooling & Norm** | `GlobalAveragePooling2D` → `BatchNormalization` | Compresses spatial maps to 1,280 features; stabilizes head |
| **Regularization & Head** | `Dropout(0.3)` → `Dense(256, relu)` → `Dropout(0.2)` | Learns crop-disease combinations while curbing overfitting |
| **Output** | `Dense(15, softmax)` | Multi-class probability distribution over 15 classes |

---

## 📊 Model Performance & Visualizations

Evaluated independently on the unseen **`3,091`-image held-out test split** (`dataset/processed/test/`) with verified **`0` MD5 hash overlap** against training and validation sets (`model/evaluate.py`).

### Held-Out Test & Calibration Metrics

| Evaluation Metric | Score | Notes |
| :--- | :---: | :--- |
| **Test Top-1 Accuracy** | **`94.44%`** | `2,919` correct / `172` errors across `3,091` unseen images |
| **Test Top-3 Accuracy** | **`99.58%`** | True class appears within Top-3 predictions on nearly every leaf |
| **Macro Precision / Recall / F1** | **`0.9414` / `0.9483` / `0.9431`** | Unweighted average across rare (`23`) & large (`481`) classes |
| **Weighted Precision / Recall / F1** | **`0.9479` / `0.9444` / `0.9444`** | Support-weighted overall performance |
| **Val Calibration (`T = 1.193`)** | ECE `0.0129` → **`0.0054`** | NLL improved `0.1634` → `0.1600` (`3,095` validation leaves) |
| **Test Calibration (`T = 1.193`)** | ECE `0.0149` → **`0.0086`** | NLL improved `0.1757` → `0.1688`; Top-1 predictions 100% identical |

### Training Curves & Diagnostic Plots

<table>
  <tr>
    <td colspan="2" align="center">
      <img src="saved_models/training_history.png" alt="MobileNetV2 Two-Phase Training History" width="95%" />
      <br />
      <sub><b>Two-Phase Training History:</b> Phase 1 frozen-base head training (Epochs 1–4, peak val acc <code>90.92%</code>) followed by Phase 2 selective fine-tuning (Epochs 5–8, peak val acc <code>94.09%</code> at Epoch 7).</sub>
    </td>
  </tr>
  <tr>
    <td width="52%" align="center">
      <img src="evaluation/confusion_matrix_heatmap.png" alt="15x15 Test Confusion Matrix Heatmap" width="100%" />
      <br />
      <sub><b>15×15 Test Confusion Matrix</b> (<code>3,091</code> unseen test leaves)</sub>
    </td>
    <td width="48%" align="center">
      <img src="evaluation/per_class_f1_chart.png" alt="Per-Class Test Precision Recall and F1 Chart" width="100%" />
      <br />
      <sub><b>Per-Class Precision, Recall &amp; F1-Score</b> (sorted by F1)</sub>
    </td>
  </tr>
</table>

<details>
<summary><b>📋 View Full 15-Class Test Classification Breakdown</b></summary>

| # | Class Folder | Crop | Support | Correct | Precision | Recall | F1-Score |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 0 | `Pepper__bell___Bacterial_spot` | Bell Pepper | 149 | 147 | 0.9735 | 0.9866 | **0.9800** |
| 1 | `Pepper__bell___healthy` | Bell Pepper | 221 | 217 | 0.9954 | 0.9819 | **0.9886** |
| 2 | `Potato___Early_blight` | Potato | 150 | 148 | 1.0000 | 0.9867 | **0.9933** |
| 3 | `Potato___Late_blight` | Potato | 150 | 143 | 0.9408 | 0.9533 | **0.9470** |
| 4 | `Potato___healthy` | Potato | 23 | 23 | 0.8846 | 1.0000 | **0.9388** |
| 5 | `Tomato_Bacterial_spot` | Tomato | 319 | 312 | 0.9043 | 0.9781 | **0.9398** |
| 6 | `Tomato_Early_blight` | Tomato | 150 | 133 | 0.8750 | 0.8867 | **0.8808** |
| 7 | `Tomato_Late_blight` | Tomato | 285 | 231 | 0.9872 | 0.8105 | **0.8902** |
| 8 | `Tomato_Leaf_Mold` | Tomato | 143 | 141 | 0.8494 | 0.9860 | **0.9126** |
| 9 | `Tomato_Septoria_leaf_spot` | Tomato | 265 | 251 | 0.8423 | 0.9472 | **0.8917** |
| 10 | `Tomato_Spider_mites_Two_spotted_spider_mite` | Tomato | 252 | 242 | 0.9453 | 0.9603 | **0.9528** |
| 11 | `Tomato__Target_Spot` | Tomato | 210 | 186 | 0.9738 | 0.8857 | **0.9277** |
| 12 | `Tomato__Tomato_YellowLeaf__Curl_Virus` | Tomato | 481 | 457 | 0.9978 | 0.9501 | **0.9734** |
| 13 | `Tomato__Tomato_mosaic_virus` | Tomato | 56 | 51 | 0.9808 | 0.9107 | **0.9444** |
| 14 | `Tomato_healthy` | Tomato | 237 | 237 | 0.9713 | 1.0000 | **0.9854** |

</details>

---

## 🗂 Dataset Pipeline & 70:15:15 Split

The data engineering pipeline under `dataset/` is **100% non-destructive**—`dataset/raw/` remains untouched while all cleaned `224×224` RGB images are atomically written into `dataset/processed/{train,val,test}/`.

- **Multi-Hash Deduplication**: Scans `raw_md5`, decoded `pixel_md5`, and perceptual `dhash64` (`dataset_cleaning.py`), excluding `1` invalid file and `14` duplicates out of `20,639` raw files.
- **Specimen-Aware Stratified Splitting (`seed=42`)**: Groups visually near-identical burst captures (`dHash-64` Hamming distance `≤ 4`) into atomic clusters before splitting `70%` Train / `15%` Validation / `15%` Test, ensuring zero cross-split leakage (`split_dataset.py`).

### Crop-Level Distribution

| Crop | Classes | Raw Files | Excluded (Invalid + Dups) | Clean Unique | Train (70%) | Val (15%) | Test (15%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bell Pepper** | 2 | 2,475 | 0 | 2,475 | 1,733 | 372 | 370 |
| **Potato** | 3 | 2,152 | 0 | 2,152 | 1,506 | 323 | 323 |
| **Tomato** | 10 | 16,012 | 15 (`1` invalid, `14` dups) | 15,997 | 11,199 | 2,400 | 2,398 |
| **Total** | **15** | **20,639** | **15** | **20,624** | **14,438** | **3,095** | **3,091** |

### Supported Crops & 15 Disease Classes

<details>
<summary><b>📑 View All 15 Disease &amp; Healthy Classes (With Split Counts)</b></summary>

| # | Class Name | Crop | Disease / Condition | Pathogen / Agent | Severity | Clean | Train / Val / Test |
| :-: | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| 0 | `Pepper__bell___Bacterial_spot` | Bell Pepper | Bacterial Spot | *Xanthomonas campestris* | High | 997 | 698 / 150 / 149 |
| 1 | `Pepper__bell___healthy` | Bell Pepper | Healthy | None | None | 1,478 | 1,035 / 222 / 221 |
| 2 | `Potato___Early_blight` | Potato | Early Blight | *Alternaria solani* | Moderate | 1,000 | 700 / 150 / 150 |
| 3 | `Potato___Late_blight` | Potato | Late Blight | *Phytophthora infestans* | Critical | 1,000 | 700 / 150 / 150 |
| 4 | `Potato___healthy` | Potato | Healthy | None | None | 152 | 106 / 23 / 23 |
| 5 | `Tomato_Bacterial_spot` | Tomato | Bacterial Spot | *Xanthomonas perforans* | High | 2,127 | 1,489 / 319 / 319 |
| 6 | `Tomato_Early_blight` | Tomato | Early Blight | *Alternaria solani* | Moderate | 1,000 | 700 / 150 / 150 |
| 7 | `Tomato_Late_blight` | Tomato | Late Blight | *Phytophthora infestans* | Critical | 1,901 | 1,331 / 285 / 285 |
| 8 | `Tomato_Leaf_Mold` | Tomato | Leaf Mold | *Passalora fulva* | Moderate | 952 | 666 / 143 / 143 |
| 9 | `Tomato_Septoria_leaf_spot` | Tomato | Septoria Leaf Spot | *Septoria lycopersici* | High | 1,771 | 1,240 / 266 / 265 |
| 10 | `Tomato_Spider_mites_Two_spotted_spider_mite` | Tomato | Two-Spotted Spider Mites | *Tetranychus urticae* | High | 1,676 | 1,173 / 251 / 252 |
| 11 | `Tomato__Target_Spot` | Tomato | Target Spot | *Corynespora cassiicola* | Moderate | 1,404 | 983 / 211 / 210 |
| 12 | `Tomato__Tomato_YellowLeaf__Curl_Virus` | Tomato | Yellow Leaf Curl Virus (TYLCV) | *Begomovirus* | Critical | 3,208 | 2,246 / 481 / 481 |
| 13 | `Tomato__Tomato_mosaic_virus` | Tomato | Tomato Mosaic Virus (ToMV) | *Tobamovirus* | High | 373 | 261 / 56 / 56 |
| 14 | `Tomato_healthy` | Tomato | Healthy | None | None | 1,585 | 1,110 / 238 / 237 |

</details>

---

## 🔌 API Reference

The FastAPI service exposes interactive Swagger UI at `/docs` and ReDoc at `/redoc`.

| Method | Endpoint | Description |
| :---: | :--- | :--- |
| `GET` | `/` | Serves the AgriCure AI single-page web application (`frontend/index.html`) |
| `GET` | `/health` | Returns backend health, model readiness, class count, and supported crops |
| `GET` | `/classes` | Lists supported crops and all 15 class metadata records |
| `POST` | `/predict` | Classifies an uploaded leaf image (`JPG`, `PNG`, `WEBP`, `BMP` ≤ 15 MB); query params: `top_k` (`1..15`, default `3`), `reject_ood` (`true\|false`, default `true`) |
| `GET` | `/advisories` | Returns all 15 curated disease & healthy advisory profiles |
| `GET` | `/model-info` | Returns architecture specs, held-out test metrics, and calibration summary |
| `GET` | `/dataset-stats` | Returns live raw, cleaned, and 70:15:15 split counts per class |

### Example Inference Request

```bash
curl -X POST "http://127.0.0.1:8000/predict?top_k=3&reject_ood=true" \
  -F "file=@path/to/leaf_sample.jpg"
```

<details>
<summary><b>📄 Illustrative <code>POST /predict</code> JSON Response Schema</b></summary>

```json
{
  "status": "success",
  "filename": "leaf_sample.jpg",
  "crop": "Tomato",
  "disease": "Early Blight",
  "confidence_percent": 97.42,
  "calibrated": true,
  "ood_score": 0.9481,
  "ood_warning": false,
  "prediction": {
    "class_name": "Tomato_Early_blight",
    "crop": "Tomato",
    "disease": "Early Blight",
    "severity": "Moderate",
    "pathogen": "Fungus",
    "scientific_name": "Alternaria solani",
    "confidence": 0.9742,
    "confidence_percent": 97.42,
    "reliability": "High Confidence (Calibrated)",
    "calibrated": true,
    "temperature": 1.193,
    "ood_score": 0.9481,
    "mahal_distance": 6.412,
    "pca_residual": 0.1412,
    "foliage_percent": 68.45,
    "ood_warning": false
  },
  "top_predictions": [
    { "class_name": "Tomato_Early_blight", "confidence_percent": 97.42 },
    { "class_name": "Tomato_Septoria_leaf_spot", "confidence_percent": 1.85 },
    { "class_name": "Tomato_Target_Spot", "confidence_percent": 0.51 }
  ],
  "advisory": {
    "visible_symptoms": ["..."],
    "prevention_measures": ["..."],
    "management_recommendations": ["..."],
    "organic_control": ["..."],
    "chemical_control": ["..."],
    "when_to_consult_expert": ["..."],
    "disclaimer": "..."
  }
}
```

</details>

---

## 🚀 Quick Start

### 1. Prerequisites & Installation

- **Python 3.10+** (tested with TensorFlow `>=2.11.0`, Keras `>=3.0.0`)
- Pre-trained weights (`saved_models/crop_disease_mobilenetv2.h5`) and calibration artifacts (`saved_models/ood_calibration.json`, `saved_models/ood_features.npz`) are already included in `saved_models/` for immediate inference.

```bash
git clone https://github.com/abhi-narwar/AI-Crop-Disease-Detection-Advisory.git
cd AI-Crop-Disease-Detection-Advisory

# Create and activate a virtual environment (or use your Conda env)
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Launch the Web App & API Server

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Or run the module directly:

```bash
python -m backend.main
```

Then open in your browser:
- **Web Interface (AgriCure AI)**: `http://127.0.0.1:8000`
- **Interactive Swagger Docs**: `http://127.0.0.1:8000/docs`

> **Optional Environment Variables**
> - `CORS_ALLOW_ORIGINS` — Comma-separated allowed origins (defaults to `*` with credentials disabled).
> - `MOBILENET_WEIGHTS_PATH` — Custom path to local MobileNetV2 `no_top` ImageNet weights for offline training.

### 3. Optional: Pipeline, Training, Calibration, Evaluation & Tests

<details>
<summary><b>🛠️ Developer CLI Commands (Data Prep, Training, Calibration, Evaluation &amp; Tests)</b></summary>

```bash
# 1. Audit existing dataset & splits without modifying files
python dataset/prepare_dataset.py --verify-only

# 2. Run full non-destructive cleaning, 224x224 RGB preprocessing & 70/15/15 split
python dataset/prepare_dataset.py

# 3. Verify model architecture, datasets & callbacks without training
python model/train.py --dry-run

# 4. Run full two-phase MobileNetV2 training & export artifacts
python model/train.py

# 5. Fit validation temperature scaling & OOD geometry (with read-only test verification)
python model/calibrate.py --verify-test

# 6. Run independent held-out evaluation & regenerate evaluation/ CSVs & plots
python model/evaluate.py

# 7. Verify 1-to-1 alignment between backend/advisory.json and saved_models/class_names.json
python backend/disease_advisory.py

# 8. Run automated API, preprocessing, OOD & advisory integration tests
python -m unittest tests/test_api.py -v
```

> **Note for Training / Notebook Users:** `notebooks/train_mobilenetv2_colab.ipynb` defaults to `RETRAIN_MODEL = False` so you can verify the saved `94.44%` CPU-trained model without overwriting weights; switch `RETRAIN_MODEL = True` to retrain from scratch (e.g., on Google Colab GPU).

</details>

---

## 📁 Project Structure

```text
AI-Crop-Disease-Detection-Advisory/
├── backend/
│   ├── main.py                  # FastAPI entrypoint, static UI mount & API routes
│   ├── config.py                # Paths, upload limits, OOD thresholds & CORS settings
│   ├── schemas.py               # Pydantic v2 request/response & OpenAPI models
│   ├── utils.py                 # Image validation, RGB/[-1,1] prep, OOD checks & inference
│   ├── disease_advisory.py      # 15-class advisory loader & 1-to-1 alignment validator
│   └── advisory.json            # Curated agronomic symptoms, prevention & care database
├── dataset/
│   ├── dataset_inspect.py       # Read-only raw & processed directory/label auditor
│   ├── dataset_cleaning.py      # Non-destructive invalid & multi-hash duplicate filter
│   ├── preprocess_image.py      # EXIF transpose, RGB normalization, 224x224 resize & hashing
│   ├── split_dataset.py         # Specimen-clustered 70/15/15 splitter & leakage verifier
│   ├── prepare_dataset.py       # End-to-end dataset pipeline orchestrator
│   ├── raw/                     # Original PlantVillage images (Pepper, Potato, Tomato)
│   ├── processed/               # Cleaned 224x224 RGB train / val / test directories
│   └── splits/                  # Deterministic split CSV manifests (train/val/test/summary)
├── evaluation/
│   ├── evaluation_report.json   # Full held-out test metrics & per-class confusion stats
│   ├── per_class_metrics.csv    # Precision, Recall, F1 & top confusion per class
│   ├── confusion_matrix.csv     # 15x15 confusion matrix counts
│   ├── misclassification_pairs.csv# Ranked error pairs with agronomic explanations
│   ├── test_predictions.csv     # Image-level predictions for all 3,091 test samples
│   ├── confusion_matrix_heatmap.png
│   └── per_class_f1_chart.png
├── frontend/
│   ├── index.html               # AgriCure AI 4-tab responsive interface
│   ├── style.css                # Botanical green & white responsive CSS3 theme
│   └── app.js                   # Vanilla JS client, live camera, canvas charts & PDF/HTML export
├── model/
│   ├── model.py                 # MobileNetV2 builder & fine-tuning layer unfreezer
│   ├── model_config.json        # Architecture, training phase & callback hyperparameters
│   ├── train.py                 # Hardware-aware two-phase training & export pipeline
│   ├── calibrate.py             # Validation temperature scaling & GAP OOD feature fitter
│   ├── evaluate.py              # Independent test evaluation & diagnostic visual generator
│   └── weights/                 # Local cached ImageNet MobileNetV2 no-top weights
├── notebooks/
│   └── train_mobilenetv2_colab.ipynb  # Interactive Colab/local verification & training notebook
├── saved_models/
│   ├── crop_disease_mobilenetv2.h5    # Trained 15-class MobileNetV2 model (10.26 MB)
│   ├── class_names.json               # Canonical 15-class mapping & metadata
│   ├── model_config.json              # Resolved runtime training configuration
│   ├── evaluation_metrics.json        # Saved test metrics & training history
│   ├── ood_calibration.json           # Fitted temperature (T=1.193) & OOD thresholds
│   ├── ood_features.npz               # 1,280-D centroids, precision matrix & PCA basis
│   ├── training_history.csv           # Per-epoch accuracy, loss & LR log
│   └── training_history.png           # Training vs. validation accuracy & loss plots
├── tests/
│   └── test_api.py              # End-to-end FastAPI, preprocessing, OOD & advisory tests
├── requirements.txt             # Python dependencies
└── README.md
```

---

## ⚠️ Disclaimer

> **Preliminary Decision-Support Notice:** All AI disease predictions, calibrated confidence scores, and agronomic recommendations produced by **AgriCure AI** are intended strictly for preliminary decision-support and educational purposes. They do **not** replace professional laboratory diagnostics or field inspection. Always consult a qualified local agronomist or agricultural extension officer before applying chemical or commercial crop protection treatments.
