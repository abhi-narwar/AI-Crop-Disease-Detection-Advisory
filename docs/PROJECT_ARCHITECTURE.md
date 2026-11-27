# Project System Architecture (`PROJECT_ARCHITECTURE.md`)

**System:** AgriCure AI — AI-Enabled Crop Disease Detection and Advisory System  
**Audience:** Evaluators, External Examiners & Developers  

---

## 1. High-Level End-to-End Architecture Diagram

Notice how the system cleanly splits **Offline ML Engineering** (done once to clean data, train MobileNetV2, and measure unseen accuracy) from the **Online Inference & Advisory Web Runtime** (what runs interactively when a user visits the website):

```mermaid
flowchart TD
    subgraph Offline["1. Offline Dataset & Deep Learning Pipeline"]
        RAW["dataset/raw (20,639 Raw Leaf Files)"] --> CLEAN["dataset_cleaning.py (0-byte + MD5 + pixel_md5 + dHash-64)"]
        CLEAN --> PRE["preprocess_image.py (EXIF + RGBA to RGB + 224x224 Resize)"]
        PRE --> SPL["split_dataset.py (Stratified 70/15/15 Split, seed=42)"]
        SPL --> PROC["dataset/processed (train: 14,438 | val: 3,095 | test: 3,091)"]
        PROC --> TRN["model/train.py + model.py (MobileNetV2 Two-Phase Training)"]
        TRN --> MOD["saved_models/crop_disease_mobilenetv2.h5 (10.26 MB) + class_names.json"]
        MOD --> EVL["model/evaluate.py (3,091 Test Images -> 94.44% Top-1 Accuracy)"]
    end

    subgraph Online["2. Live Web Application & FastAPI Runtime"]
        USR["Browser Client (frontend/index.html, style.css, app.js)"] -->|"GET / & /static/*"| SERVE["FastAPI Static & HTML Routes"]
        USR -->|"GET /health, /classes, /advisories, /model-info, /dataset-stats"| META["Metadata & Analytics Endpoints"]
        USR -->|"POST /predict?top_k=3 (Multipart Image Upload)"| VAL["backend/main.py & utils.py (Validation + RGB + 224x224 + [-1,1] Scaling)"]
        VAL --> INF["Loaded MobileNetV2 Model (15-Class Softmax Vector)"]
        INF --> RANK["Top-1 Crop/Disease, Confidence %, Top-3 Candidates"]
        RANK -->|"Exact Class Key Lookup"| ADV["disease_advisory.py + advisory.json"]
        ADV --> RESP["Structured JSON Response + Preliminary Disclaimer"]
        RESP --> USR
    end
```

---

## 2. Live Prediction Request Sequence Diagram

This diagram traces **every millisecond** after a user selects a leaf photograph and clicks **"Predict Disease"**:

```mermaid
sequenceDiagram
    participant U as Farmer / User Browser
    participant JS as frontend/app.js
    participant API as FastAPI (backend/main.py)
    participant SVC as CropDiseaseService (backend/utils.py)
    participant KERAS as MobileNetV2 (.h5 Model)
    participant ENG as DiseaseAdvisoryEngine (advisory.json)

    U->>JS: Selects or drops leaf image
    JS->>JS: Validates extension/MIME & <= 15 MB, shows preview, clears old result
    U->>JS: Clicks "Predict Disease"
    JS->>JS: Shows #loading-overlay spinner & disables button
    JS->>API: POST /predict?top_k=3 (FormData "file")
    API->>API: Checks filename, extension, content-type, bounded chunk read (<= 15 MB)
    API->>SVC: predict(image_bytes, top_k=3)
    SVC->>SVC: Image.verify() + load(), check 32..8192 px, RGBA->RGB, bilinear 224x224
    SVC->>SVC: mobilenet_v2.preprocess_input -> float32 tensor (1, 224, 224, 3) in [-1, 1]
    SVC->>KERAS: model.predict(tensor)
    KERAS-->>SVC: 15 Softmax probabilities (sum = 1.0)
    SVC->>ENG: get_advisory(top_class, confidence_percent)
    ENG-->>SVC: Symptoms, Prevention, Management, Consult Expert + Disclaimer (+ <80% note if low)
    SVC-->>API: Structured prediction + top_predictions[3] + advisory
    API-->>JS: HTTP 200 JSON (or HTTP 400/413/503 error detail)
    JS->>JS: Hides spinner, renders badges, confidence bar, Top-3 bars & advisory lists
```

---

## 3. Layer-by-Layer Module Blueprint

### Layer A — Data Engineering Layer (`dataset/`)
| Module | Beginner-Friendly Responsibility |
| :--- | :--- |
| [dataset_inspect.py](file:///D:/AI-Crop-Disease-Detection-Advisory/dataset/dataset_inspect.py) | Walks `dataset/raw/` without modifying any original file, counting raw files by crop/class and flagging extensions or unexpected folders. |
| [dataset_cleaning.py](file:///D:/AI-Crop-Disease-Detection-Advisory/dataset/dataset_cleaning.py) | Filters out 0-byte/corrupt files (`svn-r6Yb5c`) and removes exact or visually identical intra-class duplicates (`raw_md5`, `pixel_md5`, `dHash-64`), recording CSV logs. |
| [preprocess_image.py](file:///D:/AI-Crop-Disease-Detection-Advisory/dataset/preprocess_image.py) | Corrects EXIF rotation, removes alpha transparency onto white RGB backgrounds (`RGBA -> RGB`), resizes bilinearly to `224×224`, and tests `[-1, +1]` scaling. |
| [split_dataset.py](file:///D:/AI-Crop-Disease-Detection-Advisory/dataset/split_dataset.py) | Performs deterministic `seed=42` stratified `70/15/15` split per class, asserts 0 hash overlap before and after writing `dataset/processed/`, exports CSVs, and saves PNG charts. |

### Layer B — Deep Learning Layer (`model/`, `saved_models/`, `evaluation/`, `notebooks/`)
| Component | Role in Architecture |
| :--- | :--- |
| [model.py](file:///D:/AI-Crop-Disease-Detection-Advisory/model/model.py) | Builds the functional Keras graph: `Input(224,224,3)` -> `MobileNetV2(include_top=False, ImageNet)` -> `GlobalAveragePooling2D` -> `BatchNormalization` -> `Dropout(0.3)` -> `Dense(256, relu)` -> `Dropout(0.2)` -> `Dense(15, softmax)`. |
| [model_config.json](file:///D:/AI-Crop-Disease-Detection-Advisory/model/model_config.json) | Holds reproducible architecture parameters, learning rates, early stopping patience, class paths, and output filenames. |
| [train.py](file:///D:/AI-Crop-Disease-Detection-Advisory/model/train.py) | Streams `dataset/processed/` with `tf.data`, applies augmentation strictly to `train/`, uses inverse-frequency balanced class weights, runs Phase 1 + conditional Phase 2, and verifies saved `.h5` reload parity. |
| [calibrate.py](file:///D:/AI-Crop-Disease-Detection-Advisory/model/calibrate.py) | Fits validation Temperature Scaling (`T=1.193`), 15-class 1,280-D feature centroids, regularized Mahalanobis precision, and PCA residual thresholds strictly on `dataset/processed/val/` for 4-signal OOD rejection. |
| [evaluate.py](file:///D:/AI-Crop-Disease-Detection-Advisory/model/evaluate.py) | Evaluates the final `.h5` strictly on `dataset/processed/test` (`3,091` images), exporting `evaluation/confusion_matrix_heatmap.png`, CSV metrics, and [MODEL_EVALUATION_REPORT.md](file:///D:/AI-Crop-Disease-Detection-Advisory/docs/MODEL_EVALUATION_REPORT.md). |
| [train_mobilenetv2_colab.ipynb](file:///D:/AI-Crop-Disease-Detection-Advisory/notebooks/train_mobilenetv2_colab.ipynb) | Interactive Colab / Jupyter notebook mirroring the complete two-phase MobileNetV2 training, calibration, and test evaluation pipeline. |

### Layer C — Backend & Advisory Layer (`backend/`)
| Module | Role in Architecture |
| :--- | :--- |
| [config.py](file:///D:/AI-Crop-Disease-Detection-Advisory/backend/config.py) | Configures `IMG_SIZE=(224,224)`, dimension limits (`32..8192`), `15 MB` upload cap, allowed formats (`JPG, PNG, WEBP, BMP`), paths, and CORS origins. |
| [schemas.py](file:///D:/AI-Crop-Disease-Detection-Advisory/backend/schemas.py) | Enforces strict Pydantic v2 contracts (`HealthResponse`, `PredictResponse`, `AdvisoriesResponse`, `ModelInfoResponse`, `DatasetStatsResponse`, `ErrorResponse`). |
| [disease_advisory.py](file:///D:/AI-Crop-Disease-Detection-Advisory/backend/disease_advisory.py) & [advisory.json](file:///D:/AI-Crop-Disease-Detection-Advisory/backend/advisory.json) | Validates exact 15-class alignment on boot, attaches structured symptoms, prevention, management, safe chemical cautions, `<80%` confidence cautions, and preliminary disclaimers. |
| [utils.py](file:///D:/AI-Crop-Disease-Detection-Advisory/backend/utils.py) | Provides singleton `CropDiseaseService`, strict Pillow image validation, training-matched `[-1, 1]` scaling, Top-K probability ranking, and live dataset scan stats. |
| [main.py](file:///D:/AI-Crop-Disease-Detection-Advisory/backend/main.py) | Exposes FastAPI app with `lifespan` model warm-loading, static frontend mount, bounded streaming upload reader, and interactive OpenAPI `/docs`. |

### Layer D — Frontend Presentation Layer (`frontend/`)
| File | Role in Architecture |
| :--- | :--- |
| [index.html](file:///D:/AI-Crop-Disease-Detection-Advisory/frontend/index.html) | Semantic HTML5 single-page layout featuring sticky navigation, Hero snapshot, drag-and-drop & camera upload workspace, result & advisory card, Supported Crops grid, About & Tech Stack, Encyclopedia modal, Analytics tab, Dataset tab, and footer. |
| [style.css](file:///D:/AI-Crop-Disease-Detection-Advisory/frontend/style.css) | Botanical green-and-white design tokens (`#14532D`, `#15803D`, `#F6FAF7`, `#FFFFFF`), spinner animation, status badges, `@media print`, and breakpoints (`1024px`, `820px`, `520px`). |
| [app.js](file:///D:/AI-Crop-Disease-Detection-Advisory/frontend/app.js) | Vanilla JS controller managing `resolveApiBase()`, health polling, file/drag-drop/camera uploads, `POST /predict?top_k=3`, `clearPredictionDisplay()` integrity, Encyclopedia filter/search, light-theme `<canvas>` Confusion Matrix & Training Curves, and offline error recovery. |

---

## 4. Crucial Design Invariants (Why Integration Stays Consistent)

1. **Preprocessing Parity:** Training (`model/train.py`), dataset verification (`preprocess_image.py`), and API inference (`backend/utils.py`) all decode to 3-channel RGB, resize to `224 × 224` with bilinear filtering, and call `mobilenet_v2.preprocess_input` (`[-1.0, +1.0]`).
2. **Exact Index-to-Advisory Bijection:** Directories inside `dataset/processed/train/`, entries inside `saved_models/class_names.json`, `15` output units in `crop_disease_mobilenetv2.h5`, and keys in `backend/advisory.json` all share the exact same 15 canonical class keys (`index 0..14`).
3. **Fail-Closed Prediction Safety:** Whenever an invalid file, oversized file, or offline backend failure occurs, `clearPredictionDisplay()` clears all previous DOM nodes so stale or fabricated predictions are never shown to the user.
