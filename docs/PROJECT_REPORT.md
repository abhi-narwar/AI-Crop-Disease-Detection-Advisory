# AI-Enabled Crop Disease Detection and Advisory System

**Final Year B.Tech Major Project Documentation (`PROJECT_REPORT.md`)**  
**System Name:** AgriCure AI  
**Target Crops:** Tomato, Potato, and Bell Pepper (15 Classes)  
**Core Technologies:** TensorFlow / Keras (MobileNetV2), FastAPI, Python, HTML5, CSS3, Vanilla JavaScript  

---

## Table of Contents

1. [Abstract](#1-abstract)
2. [Introduction](#2-introduction)
3. [Problem Statement](#3-problem-statement)
4. [Project Objectives](#4-project-objectives)
5. [Existing System](#5-existing-system)
6. [Proposed System](#6-proposed-system)
7. [Literature Overview](#7-literature-overview)
8. [Technology Stack](#8-technology-stack)
9. [Dataset Description](#9-dataset-description)
10. [Dataset Preprocessing](#10-dataset-preprocessing)
11. [MobileNetV2 Architecture](#11-mobilenetv2-architecture)
12. [Transfer Learning](#12-transfer-learning)
13. [Model Training Methodology](#13-model-training-methodology)
14. [Evaluation Metrics](#14-evaluation-metrics)
15. [System Architecture](#15-system-architecture)
16. [FastAPI Backend](#16-fastapi-backend)
17. [Frontend Design](#17-frontend-design)
18. [Disease Advisory Module](#18-disease-advisory-module)
19. [Results and Discussion](#19-results-and-discussion)
20. [Limitations](#20-limitations)
21. [Future Scope](#21-future-scope)
22. [Conclusion](#22-conclusion)
23. [References](#23-references)

---

## 1. Abstract

Crop foliar diseases significantly reduce harvest quality and yield across staple vegetable crops such as Tomato, Potato, and Bell Pepper, particularly when diagnosis is delayed or relies solely on manual visual guesswork. This project presents **AgriCure AI**, a full-stack **AI-Enabled Crop Disease Detection and Advisory System** designed to provide fast, accessible leaf screening alongside safe, structured agronomic guidance. Starting from `20,639` raw leaf files sourced from a PlantVillage-structured repository across `3` crops and `15` disease/healthy classes, a reproducible, non-destructive cleaning pipeline removes `1` empty invalid file (`svn-r6Yb5c`) and `14` exact intra-class duplicates detected through raw MD5, pixel MD5, and perceptual 64-bit difference hashing (`dHash-64`). The remaining `20,624` unique images are converted to 3-channel RGB, resized to `224 × 224` pixels, and partitioned with zero cross-split data leakage into **14,438 training (70.01%)**, **3,095 validation (15.01%)**, and **3,091 independent test (14.99%)** images.

Using **MobileNetV2 Transfer Learning** pretrained on ImageNet (`include_top=False`) paired with Global Average Pooling, Batch Normalization, Dropout regularization, and a 15-class Softmax output head (`2,594,895` parameters; `10.26 MB`), the classifier undergoes two-phase training with training-only image augmentation and balanced class weights. On the unseen held-out test split of `3,091` images, the trained model achieves **94.44% Top-1 Accuracy** (`2,919 / 3,091`), **99.58% Top-3 Accuracy**, **0.9414 Macro Precision**, **0.9483 Macro Recall**, and **0.9431 Macro F1-Score**. The model is deployed via a modular **FastAPI** backend exposing validated prediction endpoints (`/health`, `/classes`, `/predict`, `/advisories`, `/model-info`, `/dataset-stats`) coupled 1-to-1 with a safety-first 15-class advisory knowledge base and a responsive green-and-white HTML5/CSS3/Vanilla JS web interface. Automated API tests (`11 / 11` passing) and headless Chrome end-to-end checks (`23 / 23` core QA checks passing) verify real-time multi-crop inference, error handling, zero fabricated outputs, and desktop/tablet/mobile responsiveness.

---

## 2. Introduction

Agriculture remains a foundational pillar of food security and rural livelihoods worldwide. Vegetable crops in the *Solanaceae* family—specifically **Tomato** (*Solanum lycopersicum*), **Potato** (*Solanum tuberosum*), and **Bell Pepper** (*Capsicum annuum*)—are cultivated at both smallholder and commercial scales, yet they are highly vulnerable to fungal, oomycete (water mold), bacterial, viral, and mite-induced foliar diseases. Fast-moving infections such as *Phytophthora infestans* (Late Blight) can destroy entire fields within days under humid conditions if growers fail to recognize early symptoms and isolate affected plants quickly.

Historically, plant pathology relied on physical field visits by agricultural extension officers or laboratory testing (microscopy, culturing, or PCR assays). While laboratory confirmation remains the diagnostic gold standard, limited rural availability, turnaround delays, and consultation costs prevent farmers from testing every suspicious leaf promptly. Recent progress in **Deep Learning** and **Computer Vision** enables computers to learn visual symptom patterns directly from digital photographs. By combining an efficient deep Convolutional Neural Network (**MobileNetV2**) with a clean web backend (**FastAPI**) and an approachable browser interface, **AgriCure AI** turns ordinary leaf photographs into preliminary disease screening reports paired with practical, non-prescriptive preventive and management steps.

---

## 3. Problem Statement

Conventional crop disease management and many existing academic prototypes suffer from four interconnected engineering gaps:

1. **Late and Subjective Field Diagnosis:** Early symptoms of distinct diseases—such as Tomato Early Blight, Septoria Leaf Spot, Target Spot, and Bacterial Spot—look very similar to the untrained eye (small brown leaf spots with yellow halos), often resulting in delayed action or mistreatment.
2. **Lack of Data Hygiene in Training Pipelines:** Many hobbyist plant-disease scripts split image folders blindly without checking for 0-byte empties, corrupted streams, transparency-channel (`RGBA`) mismatches, or near-duplicate photographs across splits. Duplicate images leaking from training into testing artificially inflate accuracy metrics.
3. **Heavyweight or Disconnected Deep Models:** Large architectures (e.g., VGG16) demand heavy disk and memory footprints, while isolated Jupyter notebooks lack REST APIs, input file validation, corrupted-upload guards, and responsive user interfaces.
4. **Unsafe Treatment Advice:** Generating automated chemical spray recommendations or fabricated pesticide dosages poses serious toxicity, crop-burn, and environmental compliance risks when visual classification is only preliminary.

Therefore, there is a clear need for an **integrated, data-verified, lightweight, and responsible AI crop diagnostic web system** that performs real neural network inference and attaches verified, non-hazardous agronomic guidance.

---

## 4. Project Objectives

The project establishes seven concrete engineering objectives aligned with final-year B.Tech software and machine learning standards:

1. **Non-Destructive Dataset Engineering:** Audit all raw leaf images read-only, exclude corrupted or duplicate entries using cryptographic (`MD5`) and perceptual (`dHash-64`) hashing, standardize images into `224 × 224` 3-channel `RGB` format, and construct reproducible, leak-free `70% / 15% / 15%` stratified splits.
2. **Lightweight MobileNetV2 Classifier:** Build a transfer-learning Convolutional Neural Network using ImageNet-pretrained `MobileNetV2` (`include_top=False`), `GlobalAveragePooling2D`, `Dropout`, and a 15-class `Softmax` head suitable for fast CPU inference (`~10 MB` model footprint).
3. **Controlled Two-Phase Training:** Execute hardware-aware training with class weighting, training-only augmentation, checkpointing, early stopping, and conditional top-layer fine-tuning without fabricating results.
4. **Independent Quantitative Evaluation:** Evaluate strictly on the unseen held-out test split (`3,091` images) across Accuracy, Precision, Recall, F1-Score, Macro/Weighted averages, Confusion Matrix, and misclassification error analysis.
5. **Production-Style FastAPI Backend:** Serve the trained model via validated HTTP endpoints (`/health`, `/classes`, `/predict`, `/advisories`, `/model-info`, `/dataset-stats`) using identical preprocessing to training (`[-1, 1]`), bounded upload streaming (`15 MB` limit), CORS rules, and Swagger documentation.
6. **Structured Safety-First Advisory Module:** Map all 15 predicted classes 1-to-1 to expert-aligned descriptions, visible symptoms, separate prevention vs. management steps, biological vs. cautious chemical guidance, escalation triggers, and a preliminary-diagnosis disclaimer.
7. **Full-Stack Web UI & Quality Verification:** Build a responsive green-and-white HTML5/CSS3/Vanilla JS interface connected cleanly to FastAPI and validate every layer through unit tests and live headless browser end-to-end testing.

---

## 5. Existing System

In conventional agricultural workflows and earlier baseline prototypes:

- **Manual Field Inspection:** Farmers examine leaves by eye or ask nearby agro-dealers for advice. Without formal plant pathology training, early fungal spots, bacterial blights, and viral yellowing are easily confused.
- **Laboratory Diagnosis:** Sending symptomatic plant tissue to university or regional pathology labs yields highly accurate causal identification but introduces shipping delays of several days, fee barriers, and geographic travel constraints.
- **Static Web Articles & Unintegrated Notebooks:** Generic gardening blogs provide long text walls without image analysis or crop-specific disease filtering. Meanwhile, basic Kaggle/Colab notebooks train classifiers inside standalone cells without API endpoints, corrupted-file rejection, Top-3 probability visibility, or error-resilient user interfaces.

---

## 6. Proposed System

The **AgriCure AI** system replaces fragmented diagnosis with a unified, transparent pipeline:

- **Leak-Free Data Foundation:** Automated Python scripts inspect raw files non-destructively, eliminate exact and perceptual duplicates, and enforce `224 × 224` `RGB` formatting before any training begins.
- **Fast MobileNetV2 Transfer Learning:** Pretrained ImageNet visual representations are adapted via a compact custom head and fine-tuned on clean plant leaves to classify 15 classes cleanly even on CPU-only hardware.
- **Synchronized Backend Inference Engine:** At server startup, FastAPI loads the `.h5` weights once into memory, verifies that the 15 output neurons match `class_names.json` and `advisory.json`, validates incoming images using Pillow container checks, and returns real Softmax probabilities and Top-3 candidates.
- **Interactive Botanical Web Platform:** Farmers, students, and researchers can drag-and-drop leaf images (or capture via camera), observe live loading feedback, view Top-3 predictions with calibrated confidence bars, read separated Prevention vs. Management advisories, browse all 15 diseases in a searchable Encyclopedia, and audit real evaluation metrics and dataset splits transparently inside one web app.

---

## 7. Literature Overview

Research into image-based crop diagnostics bridges computer vision datasets, deep convolutional architectures, and mobile-first optimization:

1. **PlantVillage Open-Access Leaf Dataset — Hughes & Salathé (2015):** In *"An open access repository of images on plant health to enable the development of mobile disease diagnostics"* (`arXiv:1511.08060`), Hughes and Salathé addressed global crop yield losses by releasing an open repository of over 50,000 curated healthy and diseased leaf photographs under standardized conditions. This dataset became the foundational benchmark enabling researchers to develop smartphone and web-based automated plant health classifiers.
2. **CNN Feasibility on Leaf Pathology — Mohanty, Hughes, & Salathé (2016):** In *"Using Deep Learning for Image-Based Plant Disease Detection"* (*Frontiers in Plant Science*), Mohanty et al. demonstrated that deep Convolutional Neural Networks (AlexNet and GoogLeNet) trained via transfer learning could classify crop-disease pairs from PlantVillage leaf images with `99.35%` held-out accuracy. At the same time, their findings highlighted sensitivity to imaging conditions and background shifts, motivating careful validation and practical user guidance.
3. **Efficient Mobile CNNs — Sandler, Howard, Zhu, Zhmoginov, & Chen (2018):** In *"MobileNetV2: Inverted Residuals and Linear Bottlenecks"* (*IEEE/CVF Conference on Computer Vision and Pattern Recognition, CVPR 2018*), Sandler et al. introduced inverted residual blocks paired with linear bottlenecks and depthwise separable convolutions. This design drastically cuts parameter counts and floating-point operations relative to heavy networks like VGG16, making MobileNetV2 ideal for fast web API serving and mobile/edge agricultural deployment.
4. **Large-Scale Pretrained Visual Features — Russakovsky et al. (2015):** In *"ImageNet Large Scale Visual Recognition Challenge"* (*International Journal of Computer Vision*, Vol. 115, Issue 3, pp. 211–252), Russakovsky et al. established the 1,000-category ImageNet benchmark. Feature extractors pretrained on millions of natural images learn hierarchical edges, spots, and color gradients that transfer directly into specialized agricultural leaf domains.

**Gap Addressed by AgriCure AI:** Rather than stopping at notebook classification accuracy, this project integrates multi-hash deduplication (`MD5` + `dHash-64`) prior to splitting, CPU-aware conditional two-phase transfer learning, production-style FastAPI validation, non-prescriptive safety-checked advisory rules, and verified end-to-end browser QA.

---

## 8. Technology Stack

In plain English, every software layer uses standard, open-source Python and web engineering tools chosen for reliability, clarity, and speed:

| System Layer | Technologies Used | Purpose in This Project |
| :--- | :--- | :--- |
| **Programming Languages** | Python (`3.10`), HTML5, CSS3, ES6 Vanilla JavaScript | Core backend/ML pipeline and zero-framework browser interface |
| **Deep Learning & Training** | TensorFlow (`>=2.11.0`), Keras (`>=3.0.0`), ImageNet MobileNetV2 | Pretrained CNN backbone, transfer learning, training callbacks & `.h5` inference |
| **Image Processing & Hashing** | Pillow (`>=9.5.0`), NumPy (`>=1.24.0`), `hashlib` | Image header verification, EXIF correction, RGBA-to-RGB normalization, bilinear `224×224` resizing & MD5/dHash-64 hashing |
| **Data Science & Visualization** | Pandas (`>=1.5.0`), Scikit-learn (`>=1.2.0`), Matplotlib (`>=3.7.0`), Seaborn (`>=0.12.0`) | Balanced class weight calculation, classification metrics, confusion matrices & training graphs |
| **Backend Web Framework** | FastAPI (`>=0.100.0`), Uvicorn (`>=0.20.0`), Pydantic (`>=2.0.0`), `python-multipart` | Asynchronous REST API endpoints, startup lifecycle loading, Swagger `/docs` & strict JSON validation |
| **Frontend UI** | Semantic HTML5, CSS Grid/Flexbox, Fetch API, FileReader API, HTML5 Canvas | Drag-and-drop upload workspace, Top-3 bars, 15-disease Encyclopedia & interactive metric canvases |
| **Automated Testing & QA** | `unittest`, FastAPI `TestClient`, `httpx`, Chrome DevTools Protocol (`chrome.exe`) | Automated API endpoint verification, preprocessing checks & real headless browser E2E/responsive testing |

---

## 9. Dataset Description

The project operates on the existing local leaf dataset under `dataset/raw/`, containing **3 crops** divided into **15 distinct classes** (`12` disease classes + `3` healthy classes). After auditing all `20,639` raw files, excluding `1` corrupted/empty file and `14` exact duplicates, **`20,624` clean unique images** form the verified modeling dataset.

### Crop-Level Overview

| Crop | Raw Folder | Classes | Raw Files | Clean Unique Images | Train (70%) | Validation (15%) | Test (15%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Bell Pepper** | `dataset/raw/Pepper` | 2 | 2,475 | 2,475 | 1,733 | 372 | 370 |
| **Potato** | `dataset/raw/Potato` | 3 | 2,152 | 2,152 | 1,506 | 323 | 323 |
| **Tomato** | `dataset/raw/Tomato` | 10 | 16,012 | 15,997 | 11,199 | 2,400 | 2,398 |
| **Total** | **3 Crop Roots** | **15** | **20,639** | **20,624** | **14,438 (70.01%)** | **3,095 (15.01%)** | **3,091 (14.99%)** |

### Exact 15-Class Breakdown & Split Counts

| Index | Class Folder Name | Crop | Condition Type | Raw Files | Invalid | Duplicates | Clean Unique | Train | Val | Test |
| :-: | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | `Pepper__bell___Bacterial_spot` | Bell Pepper | Bacterial Spot | 997 | 0 | 0 | 997 | 698 | 150 | 149 |
| 1 | `Pepper__bell___healthy` | Bell Pepper | Healthy | 1,478 | 0 | 0 | 1,478 | 1,035 | 222 | 221 |
| 2 | `Potato___Early_blight` | Potato | Early Blight | 1,000 | 0 | 0 | 1,000 | 700 | 150 | 150 |
| 3 | `Potato___Late_blight` | Potato | Late Blight | 1,000 | 0 | 0 | 1,000 | 700 | 150 | 150 |
| 4 | `Potato___healthy` | Potato | Healthy | 152 | 0 | 0 | 152 | 106 | 23 | 23 |
| 5 | `Tomato_Bacterial_spot` | Tomato | Bacterial Spot | 2,127 | 0 | 0 | 2,127 | 1,489 | 319 | 319 |
| 6 | `Tomato_Early_blight` | Tomato | Early Blight | 1,000 | 0 | 0 | 1,000 | 700 | 150 | 150 |
| 7 | `Tomato_Late_blight` | Tomato | Late Blight | 1,909 | 0 | 8 | 1,901 | 1,331 | 285 | 285 |
| 8 | `Tomato_Leaf_Mold` | Tomato | Leaf Mold | 952 | 0 | 0 | 952 | 666 | 143 | 143 |
| 9 | `Tomato_Septoria_leaf_spot` | Tomato | Septoria Leaf Spot | 1,771 | 0 | 0 | 1,771 | 1,240 | 266 | 265 |
| 10 | `Tomato_Spider_mites_Two_spotted_spider_mite` | Tomato | Two-Spotted Spider Mites | 1,676 | 0 | 0 | 1,676 | 1,173 | 251 | 252 |
| 11 | `Tomato__Target_Spot` | Tomato | Target Spot | 1,404 | 0 | 0 | 1,404 | 983 | 211 | 210 |
| 12 | `Tomato__Tomato_YellowLeaf__Curl_Virus` | Tomato | Tomato Yellow Leaf Curl Virus | 3,209 | 1 | 0 | 3,208 | 2,246 | 481 | 481 |
| 13 | `Tomato__Tomato_mosaic_virus` | Tomato | Tomato Mosaic Virus | 373 | 0 | 0 | 373 | 261 | 56 | 56 |
| 14 | `Tomato_healthy` | Tomato | Healthy | 1,591 | 0 | 6 | 1,585 | 1,110 | 238 | 237 |

**Dataset Imbalance Note:** Notice that `Tomato__Tomato_YellowLeaf__Curl_Virus` has `3,208` clean images whereas `Potato___healthy` (`152`) and `Tomato__Tomato_mosaic_virus` (`373`) are much smaller classes. This motivates using both **stratified splitting** and **inverse-frequency balanced class weights** during training.

---

## 10. Dataset Preprocessing

The modular pipeline in `dataset/` (`dataset_inspect.py`, `dataset_cleaning.py`, `preprocess_image.py`, `split_dataset.py`, orchestrated via `prepare_dataset.py`) cleans and prepares all images while leaving `dataset/raw/` 100% untouched:

1. **Integrity Audit & Invalid File Exclusion (`dataset_cleaning.py`):**
   - Every file is opened read-only via Pillow (`img.verify()` followed by full `img.load()` pixel decoding) to catch truncated headers, unsupported formats, or zero-byte artifacts.
   - Exactly **1 invalid file** was identified and excluded non-destructively: `dataset/raw/Tomato/Tomato__Tomato_YellowLeaf__Curl_Virus/svn-r6Yb5c` (`0` bytes).
2. **Cryptographic & Perceptual Duplicate Detection (`preprocess_image.py`):**
   - *Raw MD5* checks whether two files are byte-for-byte identical.
   - *Pixel MD5* hashes the decoded RGB array so re-saved headers still match.
   - *Perceptual Difference Hash (`dHash-64`)* shrinks images to `9 × 8` grayscale and encodes horizontal brightness differences into 64 bits to catch slight recompression duplicates.
   - Total detected duplicates: **14 exact intra-class duplicates** (`8` in `Tomato_Late_blight` and `6` in `Tomato_healthy`), and `0` cross-class duplicates.
3. **EXIF Correction, RGB Conversion & `224 × 224` Resizing:**
   - **Why RGB Normalization Matters:** Standard Convolutional Neural Networks expect 3 color channels (`Red`, `Green`, `Blue`). One raw Bell Pepper image (`42f083e2...Screen Shot...png`) had an `RGBA` transparency channel (`4` channels); converting it onto a white RGB background prevents channel-mismatch crashes.
   - All `20,624` unique valid images were bilinearly resized to `224 × 224` pixels and saved as JPEG inside staging directories before cleanly updating `dataset/processed/`.
4. **Leak-Free Stratified `70 / 15 / 15` Split (`seed=42`):**
   - **Simple English — What is Stratified Splitting & Data Leakage?** *Stratified splitting* divides each disease class separately by 70%/15%/15% so even rare classes like `Potato___healthy` appear in the validation and test sets in equal proportions. *Data leakage* occurs when a copy of the same leaf photo appears in both training and test sets, making accuracy artificially high. Pre-write and post-write checks verify **zero overlapping file paths or hashes** across `train`, `val`, and `test`.
5. **MobileNetV2 Tensor Scaling:**
   - During training and API inference, raw `[0, 255]` pixel values pass through `tf.keras.applications.mobilenet_v2.preprocess_input`, rescaling them into **`[-1.0, +1.0]`** using $(x / 127.5) - 1.0$.

> See exact per-class split manifests in [split_summary.csv](file:///D:/AI-Crop-Disease-Detection-Advisory/dataset/splits/split_summary.csv) and the interactive **Dataset** tab served by `GET /dataset-stats`.

---

## 11. MobileNetV2 Architecture

A **Convolutional Neural Network (CNN)** acts like a visual hierarchy: early filters detect color transitions and leaf edges, middle layers identify spot textures and powdery rings, and deep layers recognize complex disease pathology across the blade. **MobileNetV2**, introduced by Google researchers (Sandler et al., 2018), achieves strong image recognition with dramatically lower memory and CPU cost using two key building blocks:

1. **Depthwise Separable Convolutions:** Traditional convolutions filter spatial regions and mix all color channels simultaneously in one expensive operation. Depthwise separable convolution splits this into two lightweight steps: a *depthwise* filter per channel followed by a fast `1 × 1` *pointwise* projection, cutting computation by roughly 8–9x.
2. **Inverted Residuals & Linear Bottlenecks:** Instead of compressing wide tensors like ResNet, MobileNetV2 expands a compact bottleneck channel with a `1 × 1` convolution, applies fast `3 × 3` depthwise filtering, and projects back down using a **linear activation** (without ReLU at the bottleneck output) so low-dimensional leaf features are not destroyed.

### Custom Classifier Head Built in [model.py](file:///D:/AI-Crop-Disease-Detection-Advisory/model/model.py)

The project uses MobileNetV2 (`1.0` depth multiplier, `224 × 224 × 3` input, `include_top=False`) followed by a tailored classification head:

| Stage | Keras Layer (`Name`) | Output Shape | Beginner-Friendly Role |
| :-: | :--- | :--- | :--- |
| 1 | `Input` (`image_input`) | `(None, 224, 224, 3)` | Accepts normalized `[-1, 1]` 224×224 RGB leaf image batch |
| 2 | `MobileNetV2` (`mobilenetv2_1.00_224`) | `(None, 7, 7, 1280)` | Extracts 1,280 high-level visual feature maps without original 1,000-class ImageNet head |
| 3 | `GlobalAveragePooling2D` (`global_avg_pool`) | `(None, 1280)` | Averages each `7 × 7` spatial feature map into a single value, preventing huge dense weight overfitting |
| 4 | `BatchNormalization` (`head_batch_norm`) | `(None, 1280)` | Stabilizes feature scales entering the classifier head |
| 5 | `Dropout(0.3)` (`head_dropout_1`) | `(None, 1280)` | Randomly turns off 30% of activations during training so the network cannot memorize single pixels |
| 6 | `Dense(256, relu)` (`head_dense`) | `(None, 256)` | Combines visual leaf features into crop-disease patterns |
| 7 | `Dropout(0.2)` (`head_dropout_2`) | `(None, 256)` | Applies second 20% regularization barrier before final scoring |
| 8 | `Dense(15, softmax)` (`predictions`) | `(None, 15)` | Converts raw scores into 15 probabilities summing to `1.0` (100%) |

- **Total Model Parameters:** `2,594,895` (`crop_disease_mobilenetv2.h5` exported size: **`10.26 MB`**).
- **Suitability for Agricultural Web Deployment:** At `10.26 MB`, the trained model loads in `~1.8s` and runs real CPU inference in fractions of a second inside FastAPI, making it practical on standard student laptops and low-cost web hosts.

---

## 12. Transfer Learning

**Transfer Learning** in simple words means *"do not teach a network how to see from scratch when it already learned general vision on millions of pictures."* Training a deep CNN from random weights requires huge GPU clusters and massive datasets. Instead, we start from MobileNetV2 weights already trained on **ImageNet** (`1,000` object categories). Edges, vein textures, spots, and color variations are universal visual building blocks.

In [model.py](file:///D:/AI-Crop-Disease-Detection-Advisory/model/model.py) and [train.py](file:///D:/AI-Crop-Disease-Detection-Advisory/model/train.py), transfer learning proceeds cleanly in **two phases**:

1. **Phase 1 — Feature Extraction (Frozen Base Model):** We set `base_model.trainable = False` and pass `training=False` through `mobilenetv2_1.00_224`. All ImageNet convolutional filters stay locked so large initial gradients from our freshly initialized 15-class head do not erase valuable pretrained features. Only the custom classifier head trains (`lr = 0.001`).
2. **Phase 2 — Conditional Fine-Tuning:** Once Phase 1 converges cleanly (`val_accuracy = 90.92%`, between `70%` stability and `99.5%` saturation bounds), `unfreeze_for_fine_tuning()` unfreezes the deeper convolutional blocks (`layers[100:]` upwards) with a **20× smaller learning rate** (`5e-5` -> `2.5e-5`), while keeping all `BatchNormalization` layers frozen (`freeze_batch_norm=True`) to avoid destabilizing running mean/variance statistics on `batch_size=16`.

---

## 13. Model Training Methodology

Actual model training was executed locally on `dataset/processed/` using [train.py](file:///D:/AI-Crop-Disease-Detection-Advisory/model/train.py) and [model_config.json](file:///D:/AI-Crop-Disease-Detection-Advisory/model/model_config.json) (with an equivalent Google Drive GPU notebook available at [train_mobilenetv2_colab.ipynb](file:///D:/AI-Crop-Disease-Detection-Advisory/notebooks/train_mobilenetv2_colab.ipynb)).

### Hardware-Aware Configuration & Overfitting Controls
- **Observed Hardware:** `12` CPU cores, `7.34 GB` system RAM (`1.43 GB` free at start), `0` GPUs -> automatically selected memory-safe **`batch_size = 16`**.
- **Optimizer & Loss:** **Adam** optimizer (`categorical_crossentropy` loss over one-hot `15`-class vectors, `accuracy` metric).
- **Training-Only Augmentation:** Applied dynamically *only* to `train_ds` (`val_ds` and `test_ds` remain unaugmented): horizontal flip, vertical flip, random brightness (`max_delta=15.0`), and random contrast (`0.9` to `1.1`).
- **Balanced Class Weights:** Computed via `sklearn.utils.class_weight.compute_class_weight("balanced", ...)` strictly from the `14,438` training images so rare classes receive fair gradient emphasis.
- **Callbacks Used:**
  - `ModelCheckpoint`: Saves weights strictly when `val_accuracy` improves.
  - `EarlyStopping`: Monitors `val_loss` (`patience=2`, `restore_best_weights=True`).
  - `ReduceLROnPlateau`: Halves learning rate (`factor=0.5`, `patience=1`) when `val_loss` stalls.

### Recorded Epoch-by-Epoch Training Metrics ([training_history.csv](file:///D:/AI-Crop-Disease-Detection-Advisory/saved_models/training_history.csv))

| Epoch | Training Phase | Train Accuracy | Val Accuracy | Train Loss | Val Loss | Learning Rate |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | Phase 1 (Frozen Base) | 74.30% | 86.56% | 0.8254 | 0.3955 | `1.00e-03` |
| 2 | Phase 1 (Frozen Base) | 82.63% | 87.82% | 0.5291 | 0.3460 | `1.00e-03` |
| 3 | Phase 1 (Frozen Base) | 84.61% | 90.08% | 0.4663 | 0.2861 | `1.00e-03` |
| 4 | Phase 1 (Frozen Base) | 85.82% | 90.92% | 0.4231 | 0.2621 | `1.00e-03` |
| 5 | Phase 2 (Fine-Tuned) | 83.13% | 82.42% | 0.4954 | 0.6903 | `5.00e-05` |
| 6 | Phase 2 (Fine-Tuned) | 88.21% | 81.36% | 0.3401 | 0.7337 | `5.00e-05` |
| **7** | **Phase 2 (Fine-Tuned — Best)** | **92.31%** | **94.09%** | **0.2065** | **0.1634** | **`2.50e-05`** |
| 8 | Phase 2 (Fine-Tuned) | 93.25% | 92.44% | 0.1842 | 0.2261 | `2.50e-05` |

> **Training Observation:** Notice how learning-rate reduction (`5e-5 -> 2.5e-5` before Epoch 7) immediately stabilized fine-tuning, lifting validation accuracy from `90.92%` (Phase 1 peak) to **`94.09%`** (`val_loss = 0.1634`). Checkpoint comparison selected the **Phase 2 (Fine-Tuned)** best model as `saved_models/crop_disease_mobilenetv2.h5`, and reload verification confirmed bit-exact inference parity (`max_abs_diff = 0.00e+00`, `allclose = True`).

![Training History Curves](../saved_models/training_history.png)

---

## 14. Evaluation Metrics

To evaluate real performance honestly on unseen test data (`3,091` images), standard multi-class classification metrics are computed in [evaluate.py](file:///D:/AI-Crop-Disease-Detection-Advisory/model/evaluate.py):

- **Top-1 Test Accuracy:** Fraction of test leaves where the model's highest-probability prediction equals the true label.
$$\text{Accuracy} = \frac{\text{Total Correct Predictions}}{\text{Total Test Images}}$$
- **Top-3 Accuracy:** Percentage of test images where the true disease appears among the model's top three probability candidates—useful when visually overlapping diseases tie closely.
- **Precision (*"Avoids False Alarms"*):** Out of all images predicted as class $c$, how many actually belong to class $c$:
$$\text{Precision}_c = \frac{TP_c}{TP_c + FP_c}$$
- **Recall / Sensitivity (*"Catches True Cases"*):** Out of all leaves that truly have disease $c$, how many did the model successfully identify:
$$\text{Recall}_c = \frac{TP_c}{TP_c + FN_c}$$
- **F1-Score:** Harmonic mean of Precision and Recall, punishing extreme imbalance between false positives and false negatives:
$$F_1 = \frac{2 \times \text{Precision} \times \text{Recall}}{\text{Precision} + \text{Recall}}$$
- **Macro Average vs. Weighted Average:** *Macro Average* gives all 15 classes equal `1/15` weight regardless of sample count (`Support`), exposing weak performance on rare classes; *Weighted Average* scales each class's score by its test `Support`.
- **Confusion Matrix:** A `15 × 15` table where rows represent actual true classes and columns represent model predictions. Correct predictions lie along the diagonal; off-diagonal counts reveal exact pairs of diseases the network confuses.

---

## 15. System Architecture

The system cleanly separates offline data engineering/training from online real-time web inference:

```mermaid
flowchart TD
    subgraph Offline["Offline Data & Model Engineering Pipeline"]
        RAW["dataset/raw (20,639 Read-Only Files)"] --> CLEAN["dataset_cleaning.py (0-byte + MD5 + dHash-64)"]
        CLEAN --> PREP["preprocess_image.py (EXIF + RGB + 224x224 Resize)"]
        PREP --> SPLIT["split_dataset.py (70/15/15 Stratified Seed=42)"]
        SPLIT --> PROC["dataset/processed (train 14,438 | val 3,095 | test 3,091)"]
        PROC --> TRAIN["train.py (MobileNetV2 2-Phase Transfer Learning)"]
        TRAIN --> SAVED["saved_models/crop_disease_mobilenetv2.h5 + class_names.json"]
        SAVED --> EVAL["evaluate.py (Held-Out 3,091-Image Test Evaluation)"]
    end

    subgraph Online["Online Web Inference & Advisory Runtime"]
        USER["User Browser (index.html + style.css + app.js)"] -->|"POST /predict?top_k=3 (Image Upload)"| API["FastAPI Backend (main.py)"]
        API --> VAL["Image Validation & Preprocess (RGB -> 224x224 -> [-1, 1])"]
        VAL --> MODEL["Loaded MobileNetV2 Weights (15-Class Softmax)"]
        MODEL --> TOP3["Predicted Crop, Disease, Confidence % & Top-3 Candidates"]
        TOP3 -->|"1-to-1 Class Key"| ADV["disease_advisory.py + advisory.json"]
        ADV --> JSON["Structured JSON Response + Preliminary Disclaimer"]
        JSON --> USER
    end
```

---

## 16. FastAPI Backend

The backend (`backend/`) adopts a clean separation of concerns:
- [config.py](file:///D:/AI-Crop-Disease-Detection-Advisory/backend/config.py): Central file paths, `IMG_SIZE = (224, 224)`, dimension guards (`32×32` to `8192×8192`), `15 MB` upload cap, `1 MB` read chunk size, supported formats (`JPEG, PNG, WEBP, BMP`), and spec-compliant CORS rules.
- [schemas.py](file:///D:/AI-Crop-Disease-Detection-Advisory/backend/schemas.py): Strict **Pydantic v2** response schemas (`HealthResponse`, `ClassesResponse`, `PredictResponse`, `AdvisoryDetail`, `ModelInfoResponse`, `DatasetStatsResponse`, `ErrorResponse`).
- [utils.py](file:///D:/AI-Crop-Disease-Detection-Advisory/backend/utils.py): Singleton `CropDiseaseService` that loads `crop_disease_mobilenetv2.h5` once during FastAPI `lifespan` startup, verifies 15-class output alignment, validates raw image headers (`img.verify()` + `img.load()`), composes transparent PNGs onto white RGB backgrounds, resizes with `BILINEAR`, and applies `mobilenet_v2.preprocess_input`.
- [main.py](file:///D:/AI-Crop-Disease-Detection-Advisory/backend/main.py): Serves static frontend files, streams uploads via bounded chunks (`HTTP 413` if oversized, `HTTP 400` if invalid/corrupted, `HTTP 503` if model unready, `HTTP 500` structured handler on unexpected faults), and exposes interactive Swagger documentation at `/docs`.

### Implemented REST Endpoints

| Endpoint | HTTP Method | Key Function |
| :--- | :---: | :--- |
| `/` | `GET` | Serves the single-page AgriCure AI frontend ([index.html](file:///D:/AI-Crop-Disease-Detection-Advisory/frontend/index.html)). |
| `/health` | `GET` | Reports backend status (`healthy` / `degraded`), `model_ready`, model path, `classes_count`, and supported crops. |
| `/classes` | `GET` | Returns ordered 15-class metadata grouped by Bell Pepper, Potato, and Tomato. |
| `/predict` | `POST` | Validates leaf image upload (`file`), executes MobileNetV2 inference (`top_k=3` default), and returns crop, disease, confidence %, top candidates, and full advisory. |
| `/advisories` | `GET` | Serves all 15 disease/healthy advisory records and preliminary disclaimer. |
| `/model-info` | `GET` | Returns architecture metadata, training accuracy/loss curves, classification report, and confusion matrix. |
| `/dataset-stats` | `GET` | Dynamically aggregates raw, excluded duplicate/invalid, and split image totals from `dataset/`. |

---

## 17. Frontend Design

The browser application (`frontend/index.html`, `frontend/style.css`, `frontend/app.js`) is engineered in pure **HTML5, CSS3, and Vanilla JavaScript** with zero external CDN dependencies (offline-capable, including an inline SVG leaf favicon):

- **Green-and-White Botanical Theme:** Uses deep forest accents (`#14532D`, `#15803D`, `#16A34A`) over light leaf-mint and white surfaces (`#F6FAF7`, `#ECF6EF`, `#FFFFFF`) with high-contrast badges for Crop, Health Status (`Healthy` vs `Diseased`), Severity (`Critical`, `High`, `Moderate`, `None`), and Pathogen type.
- **4-Tab Functional Workspace:**
  1. **Diagnostics:** Hero section & live backend snapshot card, drag-and-drop / browse / live camera capture upload zone, corrupted-preview inline handling, spinning MobileNetV2 loading overlay, Prediction Result Card with confidence bar + Top-3 breakdown, structured Symptoms/Management/Prevention/Expert-Escalation sections, Supported Crops cards, About Project, and Technology Stack.
  2. **Encyclopedia:** Filterable by crop pills (`All Crops`, `Bell Pepper`, `Potato`, `Tomato`) and live keyword search across disease names, pathogens, and symptoms, opening detailed advisory modals.
  3. **Model Metrics:** Renders verified KPIs (`94.44%`, `99.58%`, `94.31%`, `94.14%`), custom HTML5 `<canvas>` `15 × 15` Confusion Matrix heatmap & Training Curves, plus per-class report table.
  4. **Dataset:** Displays live verified totals (`20,624` clean images across `14,438 / 3,095 / 3,091`) and 6-column per-class table.
- **API Resilience & Integrity Controls:** Smart `resolveApiBase()` handles same-origin FastAPI hosting, `file://`, `?api=` overrides, and local static servers; `clearPredictionDisplay()` guarantees stale prior predictions are cleared whenever a new image is chosen or an API/network failure occurs; responsive CSS breakpoints (`<=1024px`, `<=820px` collapsible hamburger nav, `<=520px`) eliminate horizontal overflow at `1280px`, `768px`, and `375px`.

---

## 18. Disease Advisory Module

Implemented in [disease_advisory.py](file:///D:/AI-Crop-Disease-Detection-Advisory/backend/disease_advisory.py) and [advisory.json](file:///D:/AI-Crop-Disease-Detection-Advisory/backend/advisory.json), the agronomic advisory module closes the gap between classification probabilities and safe agricultural decisions:

1. **Exact 1-to-1 Schema Validation:** On backend initialization, `verify_advisory_class_alignment()` enforces exact key equality between `saved_models/class_names.json` and `backend/advisory.json`, guaranteeing that all 15 model classes possess 22 required fields (`visible_symptoms`, `favorable_conditions`, `prevention_measures`, `management_recommendations`, `organic_control`, `chemical_control`, `when_to_consult_expert`, `disclaimer`, etc.).
2. **Clear Separation of Prevention vs. Treatment:** Preventive steps taken *before* disease arrives (certified seed, crop rotation away from *Solanaceae*, mulching, drip irrigation, plant spacing) are explicitly separated from immediate post-symptom management (dry-foliage pruning, tool disinfection, non-composting disposal).
3. **Safety-First Non-Prescriptive Guidance:** The knowledge base deliberately **avoids fabricated pesticide concentrations, dosages, or unverified chemical recipes**. Under `chemical_control`, farmers are instructed to consult a licensed local agronomist for registered options and mandatory pre-harvest intervals.
4. **Dynamic Confidence Caution & Mandatory Disclaimer:** Whenever Top-1 confidence drops below **`80.0%`**, `get_advisory()` attaches an explicit `confidence_note` advising a sharper, well-lit leaf photograph. Every prediction and encyclopedia view displays the `PRELIMINARY_DISCLAIMER` stating that AI output is decision support only and requires expert confirmation.

---

## 19. Results and Discussion

### Overall Held-Out Test Performance (`3,091` Unseen Test Images)

| Evaluation Metric | Score | Meaning in Practice |
| :--- | :---: | :--- |
| **Test Top-1 Accuracy** | **94.44%** (`2,919 / 3,091`) | Only `172` mistakes out of `3,091` completely unseen test leaves |
| **Test Top-3 Accuracy** | **99.58%** | The true disease is present inside the Top-3 candidate bars `99.58%` of the time |
| **Macro Precision** | **0.9414** (`94.14%`) | Strong average precision across both rare (`23` test leaves) and large (`481` test leaves) classes |
| **Macro Recall** | **0.9483** (`94.83%`) | High average sensitivity catching infected leaves across all 15 categories |
| **Macro F1-Score** | **0.9431** | Balanced unweighted performance across rare and dominant classes |
| **Weighted F1-Score** | **0.9444** | Overall distribution-weighted accuracy and precision-recall harmony |

### Per-Class Held-Out Test Breakdown ([MODEL_EVALUATION_REPORT.md](file:///D:/AI-Crop-Disease-Detection-Advisory/docs/MODEL_EVALUATION_REPORT.md))

| Class Name | Support | Precision | Recall | F1-Score | Key Error Analysis |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Pepper__bell___Bacterial_spot` | 149 | 0.9735 | 0.9866 | **0.9800** | 1 confused with `Pepper__bell___healthy` |
| `Pepper__bell___healthy` | 221 | 0.9954 | 0.9819 | **0.9886** | 4 confused with `Pepper__bell___Bacterial_spot` |
| `Potato___Early_blight` | 150 | 1.0000 | 0.9867 | **0.9933** | Zero false positives (`100%` precision) |
| `Potato___Late_blight` | 150 | 0.9408 | 0.9533 | **0.9470** | Minor border overlap with healthy/early lesions (`7` misses) |
| `Potato___healthy` | 23 | 0.8846 | 1.0000 | **0.9388** | Smallest class (`23` samples); `100%` recall, `3` false positives from Potato Late Blight |
| `Tomato_Bacterial_spot` | 319 | 0.9043 | 0.9781 | **0.9398** | Very high recall; `33` false positives pulled from spotted tomato classes |
| `Tomato_Early_blight` | 150 | 0.8750 | 0.8867 | **0.8808** | Weakest F1 class (`12` mistaken for `Tomato_Septoria_leaf_spot`) |
| `Tomato_Late_blight` | 285 | 0.9872 | 0.8105 | **0.8902** | Lowest recall (`54` misses: `14` -> Leaf Mold, `13` -> Septoria, `8` -> Potato Late Blight) |
| `Tomato_Leaf_Mold` | 143 | 0.8494 | 0.9860 | **0.9126** | High recall; drew `14` false positives from diffuse Tomato Late Blight |
| `Tomato_Septoria_leaf_spot` | 265 | 0.8423 | 0.9472 | **0.8917** | Visual similarity among coalescing yellow-halo brown spots across Tomato diseases |
| `Tomato_Spider_mites_Two_spotted_spider_mite` | 252 | 0.9453 | 0.9603 | **0.9528** | Reliable stippling/webbing recognition |
| `Tomato__Target_Spot` | 210 | 0.9738 | 0.8857 | **0.9277** | Early pinpoints resemble Tomato Bacterial Spot (`10` confusions) |
| `Tomato__Tomato_YellowLeaf__Curl_Virus` | 481 | 0.9978 | 0.9501 | **0.9734** | Strongest large viral class (`99.78%` precision) |
| `Tomato__Tomato_mosaic_virus` | 56 | 0.9808 | 0.9107 | **0.9444** | Strong despite modest sample count (`56` test samples) |
| `Tomato_healthy` | 237 | 0.9713 | 1.0000 | **0.9854** | `100%` recall across all `237` healthy tomato leaves |

### Discussion of Confusions & Live Verification
- **Visual & Biological Overlap:** Most errors occur among **Tomato foliar spot/blight diseases** (`Tomato_Late_blight`, `Tomato_Early_blight`, `Tomato_Septoria_leaf_spot`, `Tomato_Leaf_Mold`, `Tomato__Target_Spot`) that share yellow halos or diffuse olive-brown necrotic patches at `224 × 224` resolution, plus `8` cross-crop confusions between `Tomato_Late_blight` and `Potato___Late_blight`—both caused by the identical water mold pathogen *Phytophthora infestans*. This explains why surfacing **Top-3 predictions (`99.58%` coverage)** in the web UI provides significant practical value alongside Top-1.
- **Full-Stack & QA Verification ([test_api.py](file:///D:/AI-Crop-Disease-Detection-Advisory/tests/test_api.py)):** All `12 / 12` automated FastAPI integration, calibration (`T=1.193`), and non-leaf/selfie OOD (`HTTP 422`) unit tests pass—alongside verified multi-crop browser inference for Bell Pepper (`100.00%`), Potato Early Blight (`100.00%`), and Tomato Late Blight (`98.96%`), responsive layouts across `1280px`, `768px`, and `375px` (`0` overflow, `0` console errors), and clean handling of corrupted files and backend outages.

![Confusion Matrix Heatmap](../evaluation/confusion_matrix_heatmap.png)

![Per-Class F1 Chart](../evaluation/per_class_f1_chart.png)

---

## 20. Limitations

1. **Controlled Background Bias:** The underlying dataset predominantly contains single detached leaves photographed against uniform grey/neutral surfaces. Real field photographs featuring soil backgrounds, overlapping leaves, insects, harsh midday shadows, or morning dew droplets can lower accuracy unless users center one leaf cleanly.
2. **Fixed Scope (`3` Crops / `15` Classes):** Predictions are constrained strictly to Bell Pepper (`2`), Potato (`3`), and Tomato (`10`). Uploading an unrelated crop (e.g., Rice, Wheat, Apple, or Corn) or non-plant objects will force a Softmax assignment across those 15 classes rather than rejecting out-of-distribution crops.
3. **Dataset Class Imbalance:** `Potato___healthy` (`152` clean images; `23` test) and `Tomato__Tomato_mosaic_virus` (`373` clean images; `56` test) have fewer samples than dominant Tomato classes (`3,208`), motivating careful visual cross-checking on minority predictions.
4. **Single-Label Assumption:** The Softmax head predicts one dominant condition per leaf image; if one leaf simultaneously exhibits both Early Blight and Spider Mite feeding damage, Top-3 bars must be reviewed together.
5. **Hardware & Offline Environment Scope:** Training was constrained to 8 CPU epochs (`batch_size=16`), and physical live webcam hardware (`getUserMedia`) and OS Print dialogs were not exercised inside the headless QA environment.

---

## 21. Future Scope

1. **Field-Condition ("In-The-Wild") Datasets & Out-of-Distribution Rejection:** Incorporate multi-background field photographs alongside confidence thresholding or a binary leaf/non-leaf pre-classifier to warn users when an uploaded photo does not resemble Bell Pepper, Potato, or Tomato foliage.
2. **Crop & Condition Expansion:** Extend training classes to include additional regional crops (such as Chili, Eggplant, Rice, Maize, and Wheat) as well as abiotic disorders like nitrogen, magnesium, and iron deficiencies.
3. **Edge Mobile Quantization (TensorFlow Lite):** Quantize `crop_disease_mobilenetv2.h5` to `INT8` or float16 `.tflite` format to reduce memory footprint further for zero-connectivity offline inference on rural Android smartphones.
4. **Two-Stage Leaf Localization (Object Detection):** Integrate a lightweight leaf detector before MobileNetV2 classification so users can capture whole plants in crowded fields and automatically crop individual symptomatic leaves.
5. **Multilingual Localization & Agronomist Feedback Loop:** Translate advisory JSON profiles into regional languages (e.g., Hindi, Telugu, Marathi, Tamil, Kannada) and optionally allow agricultural officers to review anonymized low-confidence submissions.

---

## 22. Conclusion

The **AI-Enabled Crop Disease Detection and Advisory System (AgriCure AI)** demonstrates how careful data hygiene, modern transfer learning, and disciplined software architecture work together to build practical agricultural decision-support tools. Rather than publishing an unverified neural network script, this project enforces zero-leakage deduplication (`20,624` clean `224 × 224` RGB images across `Bell Pepper`, `Potato`, and `Tomato`), achieves **94.44% Top-1 Accuracy**, **99.58% Top-3 Accuracy**, and **0.9431 Macro F1** on `3,091` unseen test images using a lightweight **MobileNetV2** classifier (`10.26 MB`), and integrates real inference through a validated **FastAPI** API and an accessible, responsive green-and-white web UI paired with **safe, non-prescriptive agronomic advisories**. Comprehensive testing (`11 / 11` API tests and `23 / 23` QA checks) confirms that every link in the chain—from image validation to Top-3 probabilities and structured expert-escalation guidance—operates accurately without fabricated outputs.

---

## 23. References

1. **Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018).** *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR 2018).
2. **Hughes, D. P., & Salathé, M. (2015).** *An open access repository of images on plant health to enable the development of mobile disease diagnostics.* arXiv preprint `arXiv:1511.08060`. https://arxiv.org/abs/1511.08060
3. **Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016).** *Using Deep Learning for Image-Based Plant Disease Detection.* Frontiers in Plant Science (September 2016).
4. **Russakovsky, O., Deng, J., Su, H., Krause, J., Satheesh, S., Ma, S., Huang, Z., Karpathy, A., Khosla, A., Bernstein, M., Berg, A. C., & Fei-Fei, L. (2015).** *ImageNet Large Scale Visual Recognition Challenge.* International Journal of Computer Vision (IJCV), Vol. 115, Issue 3, pp. 211–252. DOI: `10.1007/s11263-015-0816-y`
5. **Abadi, M., et al. (2015/2016).** *TensorFlow: Large-Scale Machine Learning on Heterogeneous Distributed Systems.* TensorFlow Official Documentation: https://www.tensorflow.org/
6. **Pedregosa, F., et al. (2011).** *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research (JMLR). https://scikit-learn.org/
7. **FastAPI Framework Documentation.** *FastAPI Web Framework & OpenAPI / Pydantic v2 Integration.* (Project dependency: `fastapi`, `pydantic`)
8. **Keras Applications Documentation.** *MobileNetV2 Transfer Learning API (`tensorflow.keras.applications.mobilenet_v2`).* (Project dependency: `keras`, `tensorflow`)
9. **Pillow (PIL Fork) Documentation.** *Python Imaging Library (`PIL.Image`, `ImageOps`).* (Project dependency: `pillow`)
10. **Uvicorn Documentation.** *Lightning-fast ASGI Server Implementation.* (Project dependency: `uvicorn`)
