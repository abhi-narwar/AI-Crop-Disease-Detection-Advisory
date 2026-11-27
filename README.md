# AgriCure AI — AI-Enabled Crop Disease Detection and Advisory System

**AgriCure AI** is a full-stack deep learning web application that classifies **15 leaf health categories** across **Tomato (`10`), Potato (`3`), and Bell Pepper (`2`)** using **MobileNetV2 Transfer Learning**, served through a validated **FastAPI** backend with **Temperature Scaling (`T = 1.193`)**, **4-signal non-leaf/portrait OOD rejection (`HTTP 422`)**, a **15-class safety-first agronomic advisory engine**, and an offline-ready green-and-white **HTML5 / CSS3 / Vanilla JS** interface.

---

## Key Verified Metrics & Engineering Highlights

- **Clean Dataset Pipeline (`dataset/`):** Audited `20,639` raw files read-only; excluded `1` zero-byte corrupt file and `14` exact intra-class duplicates (`raw_md5`, `pixel_md5`, `dHash-64`); standardized `20,624` unique images to `224×224` 3-channel RGB (`0` corrupt, `0` cross-split leakage across `14,438 train / 3,095 val / 3,091 test`).
- **Lightweight MobileNetV2 Model (`saved_models/crop_disease_mobilenetv2.h5`):** `2,594,895` parameters (`10.26 MB`), trained in two phases (`Phase 1` frozen ImageNet backbone + `Phase 2` top-block fine-tuning with frozen BatchNorm, peaking at `94.09%` validation accuracy at Epoch 7).
- **Held-Out Unseen Test Performance (`3,091` images, `model/evaluate.py`):**
  - **Top-1 Test Accuracy:** **94.44%** (`2,919 / 3,091`)
  - **Top-3 Test Accuracy:** **99.58%**
  - **Macro Precision / Recall / F1:** **0.9414 / 0.9483 / 0.9431**
  - **Weighted Precision / Recall / F1:** **0.9479 / 0.9444 / 0.9444**
- **Validation Calibration & OOD Guard (`model/calibrate.py`):** Fitted strictly on `dataset/processed/val/` (`T = 1.193`, reducing test ECE from `0.014878` to `0.008583`), paired with spatial variance, botanical foliage (`ExG`), cosine similarity, Mahalanobis distance, and PCA residual checks (`0 / 3,091` real leaf false rejects).
- **Automated Verification (`tests/test_api.py`):** `12 / 12` FastAPI integration, preprocessing, calibration, and selfie/OOD rejection tests passing.

---

## Project Folder Structure

```text
AI-Crop-Disease-Detection-Advisory/
├── .gitignore                        # Excludes dataset/raw/, dataset/processed/, __pycache__/, checkpoints
├── README.md                         # Project documentation, setup & VS Code launch instructions
├── requirements.txt                  # Python runtime & ML dependencies
├── run_project.bat                   # One-click Windows / VS Code launcher for FastAPI + UI
│
├── backend/                          # FastAPI REST API, image validation, OOD filter & advisory engine
│   ├── __init__.py
│   ├── advisory.json                 # 15-class safety-first agronomic knowledge base
│   ├── config.py                     # Paths, upload bounds (15 MB), and OOD/calibration thresholds
│   ├── disease_advisory.py           # 1-to-1 advisory loader, validator & disclaimer rules
│   ├── main.py                       # FastAPI routes (/health, /classes, /predict, /advisories, /model-info, /dataset-stats)
│   ├── schemas.py                    # Pydantic v2 request/response contracts
│   └── utils.py                      # Singleton MobileNetV2 inference service & 4-signal OOD gate
│
├── dataset/                          # Non-destructive dataset auditing, cleaning, preprocessing & splitting
│   ├── __init__.py
│   ├── dataset_inspect.py            # Read-only raw folder inventory
│   ├── dataset_cleaning.py           # 0-byte/corrupt removal + MD5/pixel_md5/dHash-64 deduplication
│   ├── preprocess_image.py           # EXIF fix, RGBA->white RGB composite, bilinear 224x224 resize
│   ├── split_dataset.py              # Seed-42 stratified 70/15/15 splitter + --verify-only audit
│   ├── prepare_dataset.py            # End-to-end dataset pipeline orchestrator
│   ├── raw/                          # (Gitignored) Original 20,639 raw leaf files
│   ├── processed/                    # (Gitignored) Clean 20,624 images in train/, val/, test/
│   └── splits/                       # Reproducible CSV manifests (train.csv, val.csv, test.csv, split_summary.csv)
│
├── docs/                             # B.Tech presentation deck, project reports, architecture & viva prep
│   ├── AgriCure_Project_Presentation.pptx
│   ├── DEMO_GUIDE.md
│   ├── FINAL_PROJECT_STATUS.md
│   ├── MODEL_EVALUATION_REPORT.md    # Auto-generated 3,091-image evaluation & error analysis report
│   ├── PRESENTATION_CONTENT.md
│   ├── PROJECT_ARCHITECTURE.md
│   ├── PROJECT_REPORT.md
│   └── VIVA_QUESTIONS.md
│
├── evaluation/                       # Held-out test charts, confusion matrix & prediction CSVs (from evaluate.py)
│   ├── confusion_matrix.csv
│   ├── confusion_matrix_heatmap.png
│   ├── evaluation_report.json
│   ├── misclassification_pairs.csv
│   ├── per_class_f1_chart.png
│   ├── per_class_metrics.csv
│   └── test_predictions.csv
│
├── frontend/                         # Offline-ready 4-tab green-and-white SPA (no CDN dependencies)
│   ├── app.js
│   ├── index.html
│   └── style.css
│
├── model/                            # MobileNetV2 model builder, trainer, calibration & evaluator
│   ├── __init__.py
│   ├── calibrate.py                  # Temperature scaling (T=1.193) + centroid/Mahalanobis/PCA OOD fit
│   ├── evaluate.py                   # Held-out test evaluator writing evaluation/ + docs/MODEL_EVALUATION_REPORT.md
│   ├── model.py                      # Functional MobileNetV2 architecture definition
│   ├── model_config.json             # Hyperparameters, training callbacks & output config
│   ├── train.py                      # Two-phase MobileNetV2 training pipeline (--dry-run supported)
│   └── weights/                      # Cached ImageNet no-top MobileNetV2 weights
│
├── notebooks/                        # Reproducible Google Colab / Jupyter notebook
│   └── train_mobilenetv2_colab.ipynb
│
├── saved_models/                     # Trained model weights, calibration data & history artifacts
│   ├── class_names.json              # Canonical 15-class mapping, crop metadata & evaluation summary
│   ├── crop_disease_mobilenetv2.h5   # Trained MobileNetV2 weights (10.26 MB)
│   ├── evaluation_metrics.json       # Held-out test metrics & 8-epoch history
│   ├── model_config.json             # Exported model configuration metadata
│   ├── ood_calibration.json          # Fitted temperature scaling & OOD thresholds
│   ├── ood_features.npz              # 15-class centroids, precision matrix & PCA basis
│   ├── training_history.csv          # Epoch-by-epoch accuracy, loss & learning rate log
│   └── training_history.png          # Plotted two-phase training & validation curves
│
└── tests/                            # Automated FastAPI & OOD integration tests
    └── test_api.py
```

---

## Quick Start in VS Code

### 1. Run the Web App (`FastAPI` + UI)

Using the one-click Windows launcher in VS Code terminal (`PowerShell`):

```powershell
cd D:\AI-Crop-Disease-Detection-Advisory
.\run_project.bat
```

Or launch directly with Anaconda `myenv` Python:

```powershell
D:\Anaconda\envs\myenv\python.exe -B -m backend.main
```

Then open:
- **Web Interface:** `http://127.0.0.1:8000`
- **Swagger API Docs:** `http://127.0.0.1:8000/docs`

---

## Validation, Evaluation & Testing Commands

```powershell
# 1. Verify dataset splits, image integrity & cross-split leak checks (read-only)
D:\Anaconda\envs\myenv\python.exe -B dataset/split_dataset.py --verify-only

# 2. Verify 15-class advisory JSON & MobileNetV2 class alignment
D:\Anaconda\envs\myenv\python.exe -B backend/disease_advisory.py

# 3. Verify training pipeline config & tf.data wiring without overwriting .h5 weights
D:\Anaconda\envs\myenv\python.exe -B model/train.py --dry-run

# 4. Verify validation calibration (T=1.193) & 0/3091 leaf false-reject test rate
D:\Anaconda\envs\myenv\python.exe -B model/calibrate.py --verify-test

# 5. Re-run full 3,091-image test evaluation (exports evaluation/ & docs/MODEL_EVALUATION_REPORT.md)
D:\Anaconda\envs\myenv\python.exe -B model/evaluate.py

# 6. Run all 12 automated API, preprocessing & selfie/OOD integration tests
D:\Anaconda\envs\myenv\python.exe -B -m unittest tests/test_api.py -v
```

---

## Documentation (`docs/`)

- [PROJECT_REPORT.md](file:///D:/AI-Crop-Disease-Detection-Advisory/docs/PROJECT_REPORT.md) — Complete Final-Year B.Tech Project Report
- [MODEL_EVALUATION_REPORT.md](file:///D:/AI-Crop-Disease-Detection-Advisory/docs/MODEL_EVALUATION_REPORT.md) — Held-out `3,091`-image evaluation, per-class metrics & misclassification analysis
- [FINAL_PROJECT_STATUS.md](file:///D:/AI-Crop-Disease-Detection-Advisory/docs/FINAL_PROJECT_STATUS.md) — Verified project milestone & integration summary
- [PROJECT_ARCHITECTURE.md](file:///D:/AI-Crop-Disease-Detection-Advisory/docs/PROJECT_ARCHITECTURE.md) — System architecture & prediction sequence diagrams
- [DEMO_GUIDE.md](file:///D:/AI-Crop-Disease-Detection-Advisory/docs/DEMO_GUIDE.md) — Live presentation demonstration walkthrough
- [PRESENTATION_CONTENT.md](file:///D:/AI-Crop-Disease-Detection-Advisory/docs/PRESENTATION_CONTENT.md) — 12-slide presentation script & speaker notes
- [VIVA_QUESTIONS.md](file:///D:/AI-Crop-Disease-Detection-Advisory/docs/VIVA_QUESTIONS.md) — 40+ B.Tech viva questions & technical answers
- [AgriCure_Project_Presentation.pptx](file:///D:/AI-Crop-Disease-Detection-Advisory/docs/AgriCure_Project_Presentation.pptx) — 12-slide project PowerPoint deck
