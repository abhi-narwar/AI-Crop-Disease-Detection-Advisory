# B.Tech Final Viva Questions & Answers (`VIVA_QUESTIONS.md`)

**Project:** AI-Enabled Crop Disease Detection and Advisory System (`AgriCure AI`)  
**Total Questions:** `40` (`15` Technical + `10` Machine Learning + `10` Project Implementation + `5` Future Scope)  

---

## Part 1: Technical Questions (15 Questions)

### Q1. Why did you choose FastAPI instead of Flask or Django for the backend?
**Answer:** FastAPI is fast, lightweight, and built natively on Python type hints and **Pydantic v2** schemas. It automatically validates API inputs, generates interactive **Swagger (`/docs`)** documentation out of the box, supports modern async file uploads via `UploadFile`, and fits clean inference microservices much better than heavyweight MVC frameworks like Django.

### Q2. What is Uvicorn, and what is the difference between WSGI and ASGI?
**Answer:** WSGI (used by classic Flask) handles one HTTP request synchronously at a time per worker. **ASGI** (Asynchronous Server Gateway Interface) supports async non-blocking I/O, making it better for file uploads and concurrent web requests. **Uvicorn** is the ASGI web server that actually runs our `backend.main:app` FastAPI application on `127.0.0.1:8000`.

### Q3. Why do you load the MobileNetV2 model inside FastAPI's `lifespan` startup event instead of loading it inside `/predict`?
**Answer:** Loading `crop_disease_mobilenetv2.h5` takes ~1.8 seconds and consumes memory. By loading it once into our singleton `CropDiseaseService` during server startup (`lifespan`), every `/predict` request runs inference immediately without reloading `10.26 MB` of weights from disk repeatedly.

### Q4. How does your backend validate uploaded images to reject corrupted or malicious files?
**Answer:** In [main.py](file:///D:/AI-Crop-Disease-Detection-Advisory/backend/main.py) and [utils.py](file:///D:/AI-Crop-Disease-Detection-Advisory/backend/utils.py), we check: (1) file extension (`.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`), (2) HTTP content type, (3) streaming byte limit (`15 MB`, raising HTTP `413` if exceeded), (4) Pillow `img.verify()` followed by full pixel decoding `img.load()`, and (5) pixel dimension bounds (`32×32` to `8192×8192`). Any failed decode returns HTTP `400 Bad Request` cleanly.

### Q5. What is CORS, and why did you configure `CORSMiddleware` in `backend/config.py`?
**Answer:** **CORS (Cross-Origin Resource Sharing)** is a browser security rule blocking a web page on one port/origin (for example `file://` or a frontend dev server on port `5500`) from calling an API on `http://127.0.0.1:8000` unless the server explicitly permits it. Configuring `CORSMiddleware` ensures browsers can call `/health` and `/predict` safely even when the frontend is opened separately.

### Q6. Why do you convert transparent PNG (`RGBA`) images onto a white RGB background before resizing?
**Answer:** A transparent PNG has **4 channels** (Red, Green, Blue, Alpha), whereas MobileNetV2's input shape is `(224, 224, 3)`. Naive stripping of Alpha can leave invisible transparent pixels black or distorted. In both `dataset/preprocess_image.py` and `backend/utils.py`, we composite RGBA over a clean white `(255, 255, 255)` RGB canvas first so training and API inference behave identically.

### Q7. How did you catch duplicate images in the dataset—what is the difference between MD5 and `dHash-64`?
**Answer:** **MD5** (`raw_md5` and `pixel_md5`) computes cryptographic fingerprints: even 1 changed bit alters the hash completely, catching exact byte or decoded-pixel copies. **`dHash-64` (perceptual difference hash)** shrinks an image to `9×8` grayscale and compares neighboring brightness values, catching visually identical images even if they were lightly recompressed.

### Q8. How do the frontend and backend exchange images during `POST /predict`?
**Answer:** JavaScript packages the selected image `File` inside a `FormData` object under key `"file"` and sends an asynchronous `fetch("/predict?top_k=3", { method: "POST", body: formData })`. FastAPI receives it as `UploadFile`, runs MobileNetV2 + advisory lookup, and returns structured JSON validated by Pydantic `PredictResponse`.

### Q9. What do HTTP status codes `200`, `400`, `413`, `422`, and `503` mean in your API?
**Answer:**
- `200 OK`: Request succeeded and valid prediction/data returned.
- `400 Bad Request`: Empty, corrupted, tiny (`<32×32`), disguised, or unsupported image upload.
- `413 Payload Too Large`: Uploaded file exceeded our `15 MB` cap.
- `422 Unprocessable Entity`: Non-leaf, portrait/selfie, or blank/uniform out-of-distribution upload rejected by the 4-signal OOD gate (or invalid `top_k` query range).
- `503 Service Unavailable`: Trained `.h5` model or class/advisory files are unavailable on disk.

### Q10. Why did you choose HTML5, CSS3, and Vanilla JavaScript instead of React or Angular?
**Answer:** Our frontend is a focused 4-tab single-page interface that runs natively inside any browser directly from FastAPI (`/static/`) without Node build tools, `node_modules` bloat, or external CDNs. This guarantees fast loading, easy inspection during evaluation, and clean zero-framework control over DOM updates, drag-and-drop, and HTML5 `<canvas>` charts.

### Q11. How does your frontend prevent XSS (Cross-Site Scripting) when rendering API text or filenames?
**Answer:** Every dynamic string inserted into HTML templates—such as uploaded filenames, scientific names, card descriptions, or error strings—is either assigned via safe `.textContent` or passed through `escapeHtml()` in [app.js](file:///D:/AI-Crop-Disease-Detection-Advisory/frontend/app.js), escaping `<`, `>`, `&`, `"`, and `'`.

### Q12. How are the Confusion Matrix and Training Curves drawn on the Model Metrics tab?
**Answer:** Instead of relying on external chart libraries or static pre-drawn screenshots that could go stale, `app.js` fetches live numbers from `GET /model-info` and renders crisp light-theme grids, diagonal green intensities, red off-diagonal counts, rotated axis labels, and accuracy/loss polylines dynamically onto HTML5 `<canvas>` elements.

### Q13. How does your frontend detect whether FastAPI is offline or opened via `file://`?
**Answer:** `resolveApiBase()` inspects `?api=` query overrides, checks `window.location.protocol === "file:"`, and probes `/health` on same-origin first before falling back to `http://127.0.0.1:8000` for static dev servers. If `fetch()` throws a network error, `runPrediction()` clears any prior result card, flips the header pill to **Backend Offline**, and shows the exact startup command.

### Q14. What automated tests protect your project against regressions?
**Answer:** [test_api.py](file:///D:/AI-Crop-Disease-Detection-Advisory/tests/test_api.py) runs **12 automated `unittest` + `TestClient` tests** covering frontend routes, `/health`, `/classes`, `/advisories`, `/model-info`, `/dataset-stats`, `[-1, 1]` RGBA preprocessing, multi-crop predictions, 6 invalid/corrupt `400` cases, `413` oversized uploads, `422` portrait/selfie/OOD rejections, Top-K exact summation (`<= 100.00%`), and `/docs` + CORS. Additionally, we verified live Chrome DevTools E2E flows across desktop, tablet, and mobile viewports.

### Q15. How did you verify responsive web design cleanly across screen sizes?
**Answer:** [style.css](file:///D:/AI-Crop-Disease-Detection-Advisory/frontend/style.css) uses CSS Grid/Flexbox breakpoints at `1024px`, `820px`, and `520px`, collapsing grids into single columns and switching links into `#nav-toggle` drawer navigation. We verified live pixel measurements in headless Chrome at `1280×800`, `768×1024`, and `375×812` across all 4 tabs and measured `0` horizontal overflow (`offenders: []`).

---

## Part 2: Machine Learning Questions (10 Questions)

### Q16. What is a Convolutional Neural Network (CNN), and why is it preferred over a regular MLP for leaf images?
**Answer:** A standard MLP flattens an image (`224×224×3 = 150,528` pixels) directly into dense weights, ignoring 2D spatial neighborhoods and exploding parameter count. A **CNN** slides small learnable `3×3` filters across the image, preserving spatial structure (spots, rings, vein lesions) while sharing weights efficiently across every pixel location.

### Q17. Why is MobileNetV2 especially suitable for this crop disease system compared to VGG16 or ResNet50?
**Answer:** VGG16 uses ~138M parameters (~500 MB) and ResNet50 uses ~25M parameters, making CPU web inference slow and heavy. **MobileNetV2** uses **Depthwise Separable Convolutions** and **Inverted Residuals with Linear Bottlenecks**, shrinking our complete trained model to just **`2.59M` parameters (`10.26 MB`)**, loading in ~1.8s and classifying leaves quickly on CPU or edge devices.

### Q18. What are Inverted Residuals and Linear Bottlenecks in simple English?
**Answer:** Classical residual blocks compress channels first, filter, then expand. MobileNetV2 **inverts** this: it connects thin compressed representations with skip shortcuts, expands them temporarily inside each block for rich filtering, and removes the non-linear ReLU activation at the final thin bottleneck projection (**linear bottleneck**) so compressed channels don't lose negative visual information.

### Q19. Explain Transfer Learning, `include_top=False`, and why we freeze the base model first.
**Answer:** **Transfer Learning** reuses general visual filters learned from `1.4M` ImageNet images instead of training random weights from zero. Setting `include_top=False` removes ImageNet's original 1,000-class head (cars, dogs, etc.) so we can attach our own 15-class crop classifier. We **freeze the base initially** so large random error gradients from the brand-new 15-class head do not corrupt ImageNet edge and texture filters during early epochs.

### Q20. What role do `GlobalAveragePooling2D`, `BatchNormalization`, and `Dropout` play in your classifier head?
**Answer:**
- **`GlobalAveragePooling2D`:** Averages each `7×7` spatial map into 1 number (`1,280` features total), massively shrinking dense parameters and preventing spatial memorization.
- **`BatchNormalization`:** Normalizes layer outputs to keep training smooth and fast.
- **`Dropout` (`0.3` and `0.2`):** Randomly switches off neurons during training steps so the network learns diverse disease cues instead of overfitting background artifacts.

### Q21. Why did you keep BatchNormalization layers frozen during Phase 2 fine-tuning?
**Answer:** When unfreezing `layers[100:]` with a small CPU batch size (`batch_size=16`), updating ImageNet `BatchNormalization` running mean/variance statistics from small noisy batches can destabilize accuracy (as seen on early Phase 2 transition). Keeping BatchNorm layers frozen while fine-tuning convolutional weights at tiny learning rates (`5e-5 -> 2.5e-5`) helps top filters adapt cleanly.

### Q22. Explain Softmax activation and Categorical Crossentropy loss.
**Answer:** **Softmax** takes 15 raw numbers (`logits`) from the final `Dense(15)` layer and converts them into positive probabilities between `0` and `1` whose sum equals `1.0` (`100%`). **Categorical Crossentropy** measures how far those predicted probabilities are from the true one-hot target class (`1` for the real disease, `0` elsewhere), strongly penalizing high-confidence mistakes.

### Q23. What do Adam optimizer, `EarlyStopping`, and `ReduceLROnPlateau` do during training?
**Answer:** **Adam** adapts per-parameter learning step sizes automatically using momentum and squared gradients for fast convergence. **`EarlyStopping`** stops training cleanly if validation loss fails to improve for `patience=2` epochs and restores the best weights. **`ReduceLROnPlateau`** halves the learning rate (`factor=0.5`) when validation loss stalls so the model settles smoothly into a better minimum (seen at Epoch 7: `94.09%` val acc).

### Q24. What is the difference between Accuracy, Precision, Recall, F1-Score, and Macro vs. Weighted Averages?
**Answer:**
- **Accuracy:** Overall percentage of correct predictions (`2,919 / 3,091 = 94.44%`).
- **Precision:** *"When the model says Disease X, how often is it right?"*
- **Recall:** *"Out of all true Disease X leaves, how many did the model catch?"*
- **F1-Score:** Harmonic mean balancing Precision and Recall.
- **Macro Avg** averages all 15 classes equally (even tiny `Potato___healthy` with `23` test images), exposing class-imbalance weaknesses; **Weighted Avg** weights classes by image count (`Support`).

### Q25. Which classes had the lowest scores in evaluation, and why?
**Answer:** `Tomato_Early_blight` (`0.8808` F1), `Tomato_Late_blight` (`0.8902` F1, `0.8105` recall), and `Tomato_Septoria_leaf_spot` (`0.8917` F1). In our `3,091`-image confusion matrix, diffuse olive/brown Tomato lesions under varied lighting overlap visually (`14` Tomato Late Blight mistaken for Tomato Leaf Mold, `13` for Septoria, and `8` for `Potato___Late_blight`—caused by the identical fungus-like oomycete *Phytophthora infestans*).

---

## Part 3: Project Implementation Questions (10 Questions)

### Q26. How many total raw images did you inspect, what exactly did cleaning remove, and was `dataset/raw` altered?
**Answer:** We audited `20,639` raw files across `dataset/raw/{Pepper, Potato, Tomato}` strictly **read-only**—nothing in `dataset/raw/` was ever modified or deleted. Cleaning safely logged and excluded `1` corrupted 0-byte file (`svn-r6Yb5c`) and `14` exact intra-class duplicates (`8` in `Tomato_Late_blight`, `6` in `Tomato_healthy`), leaving `20,624` clean unique images.

### Q27. How did you prevent data leakage between training, validation, and testing splits?
**Answer:** First, `dataset_cleaning.py` deduplicated across `raw_md5`, `pixel_md5`, and `dHash-64` *before* splitting so no duplicate image could land in two splits. Second, `split_dataset.py` verified zero overlap in file paths and all hashes both *before* and *after* writing `dataset/processed/{train,val,test}/` (`14,438 / 3,095 / 3,091`), achieving `0` hash overlaps across splits.

### Q28. Why did you choose `batch_size=16` during training instead of `64`?
**Answer:** In `model/train.py`, `select_batch_size()` checks system hardware automatically at runtime. Because our local laptop had `0` GPUs and `1.43 GB` free RAM (`7.34 GB` total CPU RAM), the hardware selector chose memory-safe `batch_size=16` to avoid out-of-memory paging while scaling cleanly. (Our [train_mobilenetv2_colab.ipynb](file:///D:/AI-Crop-Disease-Detection-Advisory/notebooks/train_mobilenetv2_colab.ipynb) scales up automatically on Colab T4 GPUs.)

### Q29. Why do you apply `random_flip` and `random_brightness` only to the training set and never to validation/test?
**Answer:** Training augmentation teaches the classifier to recognize leaves regardless of rotation or small lighting differences, acting as regularization against overfitting. Validation and test sets represent real unseen ground truth and must stay deterministic and unaltered so evaluation metrics remain 100% honest and reproducible.

### Q30. How do you guarantee that class indices (`0..14`) predicted by the `.h5` model match `backend/utils.py` and `advisory.json`?
**Answer:** Both `model/train.py` and `model/evaluate.py` stream folders using `class_names=class_names` from canonical [class_names.json](file:///D:/AI-Crop-Disease-Detection-Advisory/saved_models/class_names.json) (`0..14`), verified against disk folder sorting. At backend startup, `CropDiseaseService._load_metadata()` checks `loaded.output_shape[-1] == len(class_names)` (`15`) and calls `engine.validate_against_classes(class_names)` so any mismatch fails loudly instead of silently mislabeling diseases.

### Q31. Why does your `/predict` endpoint display Top-3 predictions alongside the #1 prediction?
**Answer:** Our test evaluation proved that while Top-1 accuracy is **94.44%**, **Top-3 accuracy reaches `99.58%`**. Displaying Top-3 probabilities lets users and agronomists immediately see close runner-up possibilities when two visually similar spots compete (such as Early Blight vs. Septoria Leaf Spot).

### Q32. How does your Disease Advisory Module stay safe and responsible agriculturally?
**Answer:** [disease_advisory.py](file:///D:/AI-Crop-Disease-Detection-Advisory/backend/disease_advisory.py) and [advisory.json](file:///D:/AI-Crop-Disease-Detection-Advisory/backend/advisory.json) separate **Prevention Measures** (pre-infection hygiene/rotation/spacing) from **Post-Infection Management**, highlight non-chemical/biological sanitation first, explicitly **refuse to fabricate pesticide dosages or chemical mixing rates**, instruct consulting local licensed agronomists, attach a low-confidence caution when confidence `< 80%`, and show a mandatory preliminary-prediction disclaimer on every result.

### Q33. How did you verify that MobileNetV2 preprocessing in FastAPI matches training exactly?
**Answer:** During training (`model/train.py`), Keras streams resized `(224, 224)` RGB images through `tensorflow.keras.applications.mobilenet_v2.preprocess_input` (`[-1.0, +1.0]`). In `backend/utils.py`, `preprocess_image_bytes()` converts any uploaded file to `RGB`, resizes bilinearly to `(224, 224)`, and calls the exact same `preprocess_input`. Both `test_rgba_png_preprocessing_range` (`[-1.0, 1.0]`) and QA `D3` (`max diff < 1e-4`) confirmed exact parity.

### Q34. What bug or mistake could make a frontend accidentally show "fake" or stale predictions, and how did you prevent it?
**Answer:** Two traps: (1) putting placeholder dummy numbers inside HTML or hardcoded JS fallbacks when offline, and (2) forgetting to clear old prediction results when a user uploads a new corrupted image that returns HTTP `400`. In our frontend, KPI cards start at `--`, `#result-content` starts hidden, and `clearPredictionDisplay()` wipes all previous prediction/advisory DOM nodes immediately upon selecting a new image or hitting any API/network error.

### Q35. What did `MODEL_EVALUATION_REPORT.md` vs `tests/test_api.py` verify, and why do you need both?
**Answer:** [MODEL_EVALUATION_REPORT.md](file:///D:/AI-Crop-Disease-Detection-Advisory/docs/MODEL_EVALUATION_REPORT.md) evaluates **ML scientific accuracy** across all `3,091` held-out test images (Top-1, Top-3, F1, Confusion Matrix). [test_api.py](file:///D:/AI-Crop-Disease-Detection-Advisory/tests/test_api.py) performs **automated API & OOD QA**—checking endpoint contracts, preprocessing parity, error codes (`400`/`413`/`422`), and non-leaf rejection behavior.

---

## Part 4: Future Scope Questions (5 Questions)

### Q36. What happens if someone uploads a picture of a selfie, blank screen, car, or a Wheat leaf?
**Answer:** For **non-leaf photos, human portraits/selfies, uniform canvases, or synthetic noise**, our calibrated backend (`model/calibrate.py`, Temperature Scaling `T=1.193`) runs a **4-signal OOD gate** combining spatial RGB variance, botanical Excess-Green foliage checks (`ExG`), and MobileNetV2 1,280-D embedding geometry (cosine similarity, regularized Mahalanobis distance, and PCA residual) to **politely reject non-leaf images with `HTTP 422`** (`0 / 3,091` real leaf false rejects on test data). For **unsupported other plant species** (like Rice or Wheat leaves) that still share botanical green foliage cues, future scope expands the dataset cleanly to more crops.

### Q37. Why might real field photos perform worse than PlantVillage photos, and how can field generalization be improved?
**Answer:** PlantVillage leaves are mostly single detached leaves photographed over neutral uniform backgrounds. Real fields contain soil, overlapping foliage, harsh sunlight glare, shadows, and multiple diseases on one leaf. Expanding training with labeled **in-the-wild field datasets** plus stronger color/occlusion augmentation—or running a fast leaf-detector crop stage before MobileNetV2—will directly improve farm reliability.

### Q38. How can this project run completely offline on a farmer's budget Android smartphone?
**Answer:** Because MobileNetV2 is designed specifically for mobile architectures, we can export `crop_disease_mobilenetv2.h5` via **TensorFlow Lite (TFLite)** with post-training float16 or INT8 quantization and bundle it alongside `advisory.json` inside an Android/Flutter app so inference works directly on-device in remote fields with zero internet connectivity.

### Q39. How can the system scale to help farmers beyond just these 3 crops?
**Answer:** The project is cleanly data-driven (`class_names.json`, `model_config.json`, `advisory.json`). By adding cleaned subfolders for crops like Rice, Wheat, Maize, or Chili and nutrient-deficiency classes (Nitrogen, Potassium, Iron deficiency) and retraining `MobileNetV2` on Colab GPU, the FastAPI backend and frontend Encyclopedia dynamically adapt via `/classes` and `/advisories` without rewriting UI code.

### Q40. How could this platform support regional languages and real agricultural officers cleanly?
**Answer:** Because all advisories live cleanly inside structured JSON (`backend/advisory.json`), localized language dictionaries (e.g., Hindi, Telugu, Marathi, Tamil) can be keyed directly by `class_name` + `?lang=` query parameter. Additionally, an opt-in agronomist review queue could store flagged low-confidence (`<80%`) field images for verified human expert labeling and periodic model retraining.
