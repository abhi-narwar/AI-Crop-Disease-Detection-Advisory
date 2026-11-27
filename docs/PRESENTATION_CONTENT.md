# Final Year B.Tech Presentation Content (`PRESENTATION_CONTENT.md`)

**Deck Format:** Slide-by-slide PowerPoint outline with concise slide bullets, visual recommendations, and beginner-friendly **Speaker Notes**.

---

## Slide 1: Title Slide
- **Title:** AI-Enabled Crop Disease Detection and Advisory System (`AgriCure AI`)
- **Subtitle:** Lightweight MobileNetV2 Transfer Learning, FastAPI REST Backend & Safe Agronomic Web Platform
- **Scope:** Bell Pepper, Potato, and Tomato (`15` Classes)
- **Speaker Notes:** *"Good morning respected faculty and external examiner. Our final-year major project is AgriCure AI, a full-stack deep learning web application that classifies 15 leaf health categories across Tomato, Potato, and Bell Pepper using MobileNetV2 and delivers structured prevention and management guidance."*

---

## Slide 2: Introduction & Motivation
- High agricultural losses caused by fungal, oomycete, bacterial, mite, and viral leaf diseases.
- **3 Target Crops Covered:** Tomato (`10` classes), Potato (`3` classes), Bell Pepper (`2` classes).
- Need for fast, mobile-accessible preliminary leaf screening paired with safe next steps.
- **Speaker Notes:** *"Fast-spreading infections like Late Blight can devastate Tomato and Potato fields rapidly. Farmers often cannot access pathology labs quickly, so our goal was to make preliminary leaf screening easy through an ordinary web browser."*

---

## Slide 3: Problem Statement & Existing Gaps
- Manual visual inspection suffers from symptom overlap across early spots and blights.
- Lab assays (culturing/PCR) are accurate but slow and difficult to access remotely.
- Standalone academic notebooks lack duplicate cleaning checks, API validation, UI error handling, and safe advisory rules.
- **Speaker Notes:** *"Many existing student projects skip dataset deduplication, causing inflated test scores from data leakage, or stop inside Jupyter notebooks without a safe web interface. We solved the full engineering pipeline end to end."*

---

## Slide 4: Project Objectives
- Audit & clean `20,639` raw leaf images non-destructively into leak-free `224×224` RGB splits.
- Train a compact **MobileNetV2** classifier (`10.26 MB`) via two-phase transfer learning.
- Evaluate honestly on `3,091` completely unseen held-out test images.
- Integrate a validated **FastAPI** backend, 15-class safety-checked **Advisory Engine**, and responsive green-and-white Web UI.
- **Speaker Notes:** *"Every stage was built reproducibly with zero synthetic predictions—what you see on the website is live neural network inference."*

---

## Slide 5: Literature Overview
- **Hughes & Salathé (2015):** PlantVillage open leaf repository (`arXiv:1511.08060`) enabling mobile diagnostics.
- **Mohanty, Hughes, & Salathé (2016):** Demonstrated CNN transfer learning on crop leaves (*Frontiers in Plant Science*).
- **Sandler et al. (2018):** MobileNetV2 inverted residuals & linear bottlenecks for fast lightweight vision (*IEEE CVPR*).
- **Russakovsky et al. (2015):** ImageNet benchmark providing pretrained general visual representations (*IJCV*).
- **Speaker Notes:** *"Based on PlantVillage research and MobileNetV2's lightweight design, we added multi-hash deduplication before splitting and full FastAPI + safe advisory integration."*

---

## Slide 6: Dataset Cleaning, Deduplication & Stratified Splitting
- **Raw Audited (`dataset/raw` preserved untouched):** `20,639` files.
- **Safely Excluded:** `1` zero-byte invalid file (`svn-r6Yb5c`) + `14` exact duplicates via `raw_md5`, `pixel_md5`, and perceptual `dHash-64`.
- **Standardized:** Normalized `1` RGBA PNG -> RGB and resized all **`20,624` unique images** to **`224×224` RGB**.
- **Reproducible Split (`seed=42`):** `14,438` Train (`70.01%`) | `3,095` Val (`15.01%`) | `3,091` Test (`14.99%`) — **`0` cross-split hash overlaps**.
- **Recommended Slide Visuals:** Show the live **Dataset** tab (`/dataset-stats`) or [split_summary.csv](file:///D:/AI-Crop-Disease-Detection-Advisory/dataset/splits/split_summary.csv).
- **Speaker Notes:** *"Before training a single epoch, we proved zero data leakage across train, validation, and test folders using cryptographic MD5 and perceptual dHash checks."*

---

## Slide 7: System Architecture
- **Offline Layer:** Cleaning (`dataset/`) -> Two-phase Training (`model/train.py`) -> Saved Model (`crop_disease_mobilenetv2.h5`) -> Evaluation (`model/evaluate.py`).
- **Online Runtime:** Browser (`HTML5/CSS3/JS`) -> `POST /predict?top_k=3` -> FastAPI validation + `[-1, 1]` scaling -> MobileNetV2 (`15` Softmax probabilities) -> 1-to-1 Advisory JSON lookup -> UI Card.
- **Recommended Slide Visual:** Architecture diagram from [PROJECT_ARCHITECTURE.md](file:///D:/AI-Crop-Disease-Detection-Advisory/docs/PROJECT_ARCHITECTURE.md).
- **Speaker Notes:** *"Separating offline model preparation from the online FastAPI runtime allows the server to warm-load the model once at startup and respond in real time."*

---

## Slide 8: MobileNetV2 Transfer Learning & Training Methodology
- **Backbone:** Pretrained ImageNet `MobileNetV2 (224×224×3, include_top=False)` -> `GlobalAveragePooling2D` -> `BatchNorm` -> `Dropout(0.3)` -> `Dense(256, ReLU)` -> `Dropout(0.2)` -> `Dense(15, Softmax)` (`2,594,895` params).
- **Training Strategy (`batch_size=16`, CPU-aware):** Balanced class weights + training-only augmentation + `ModelCheckpoint`, `EarlyStopping`, `ReduceLROnPlateau`.
- **2 Phases:** Phase 1 frozen base (`lr=1e-3`, `90.92%` val acc) -> Phase 2 top layers `layers[100:]` fine-tuned with frozen BatchNorm (`94.09%` peak val acc at Epoch 7).
- **Recommended Slide Visual:** Embed `saved_models/training_history.png`.
- **Speaker Notes:** *"Notice at Epoch 7 how reducing the fine-tuning learning rate boosted validation accuracy to 94.09% and minimized validation loss cleanly without overfitting."*

---

## Slide 9: Held-Out Test Evaluation Results (`3,091` Unseen Images)
- **Top-1 Test Accuracy:** **94.44%** (`2,919 / 3,091` correct)
- **Top-3 Test Accuracy:** **99.58%**
- **Macro Precision / Recall / F1:** **0.9414** / **0.9483** / **0.9431**
- **Weighted Precision / Recall / F1:** **0.9479** / **0.9444** / **0.9444**
- **Key Error Pattern:** Visually overlapping tomato foliar spots (`Tomato_Early_blight` 0.8808 F1, `Tomato_Late_blight` 0.8902 F1) & shared *Phytophthora infestans* spots with Potato (`8` misses) — mitigated via Top-3 candidate reporting (`99.58%`).
- **Recommended Slide Visuals:** Embed `evaluation/confusion_matrix_heatmap.png` and `evaluation/per_class_f1_chart.png`.
- **Speaker Notes:** *"Our Top-3 accuracy of 99.58% shows why displaying the top 3 predictions helps users compare closely related leaf diseases reliably."*

---

## Slide 10: FastAPI Backend & Safe Disease Advisory Module
- **Endpoints:** `GET /health`, `GET /classes`, `POST /predict?top_k=3`, `GET /advisories`, `GET /model-info`, `GET /dataset-stats`, Swagger `/docs`.
- **Robust Validation & OOD Gate:** Blocks corrupted/empty/non-image files (`HTTP 400`), oversized files `>15 MB` (`HTTP 413`), and rejects non-leaf / selfie / blank inputs (`HTTP 422`) via validation temperature scaling (`T=1.193`) + 4-signal botanical/feature geometry (`model/calibrate.py`).
- **Safety Guardrails:** Syncs `15` class keys 1-to-1 with `backend/advisory.json`, separates prevention from treatment, avoids fabricated pesticide dosages, adds `<80%` low-confidence caution, and embeds a mandatory preliminary-diagnosis disclaimer.
- **Speaker Notes:** *"We intentionally refused to invent chemical spray dosages and added a 4-signal out-of-distribution filter so non-leaf uploads or portraits are politely rejected with HTTP 422 instead of forced into a wrong leaf class."*

---

## Slide 11: Web UI & Full-Stack QA Summary
- **Frontend:** Responsive green-and-white 4-tab SPA (`Diagnostics`, `Encyclopedia`, `Model Metrics`, `Dataset`), offline-safe CSS/JS, drag-and-drop preview, and dynamic Canvas charts.
- **Verified QA Results:**
  - `12 / 12` Automated FastAPI integration, calibration & selfie/OOD tests passing ([test_api.py](file:///D:/AI-Crop-Disease-Detection-Advisory/tests/test_api.py)).
  - Verified live across Desktop (`1280px`), Tablet (`768px`), and Mobile (`375px`) with `0` overflow and end-to-end 3-crop predictions.
  - Known hardware note: physical webcam hardware & OS print dialog depend on host device availability.
- **Speaker Notes:** *"Every frontend chart, prediction card, and confidence bar fetches real data from FastAPI, with automatic error handling if an invalid photo is uploaded or the server stops."*

---

## Slide 12: Limitations, Future Scope & Conclusion
- **Limitations:** Trained mostly on controlled plain-background leaves; 3 crops / 15 classes fixed (leaves from unsupported crop species still require explicit crop expansion).
- **Future Scope:** Multi-crop species expansion, field-background datasets, TFLite mobile edge quantization, regional-language advisories, and expert review workflows.
- **Conclusion:** Delivered a reproducible, honest, validated, and user-friendly AI agricultural decision-support system achieving **94.44% Top-1** and **99.58% Top-3** accuracy.
- **Speaker Notes:** *"Thank you for your time. We are now happy to demonstrate the live system and answer your questions."*
