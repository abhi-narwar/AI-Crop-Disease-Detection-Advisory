# Live Viva Demonstration Guide (`DEMO_GUIDE.md`)

Follow this step-by-step checklist during your final project presentation so your live demonstration runs smoothly, confidently, and without surprises.

---

## 1. Pre-Demo Preparation (5 Minutes Before Presentation)

1. Verify test sample images are easy to pick from Windows File Explorer:
   - **Tomato sample folder:** `D:\AI-Crop-Disease-Detection-Advisory\dataset\processed\test\Tomato_Late_blight\`
   - **Potato sample folder:** `D:\AI-Crop-Disease-Detection-Advisory\dataset\processed\test\Potato___Early_blight\`
   - **Bell Pepper sample folder:** `D:\AI-Crop-Disease-Detection-Advisory\dataset\processed\test\Pepper__bell___Bacterial_spot\`
   - **Healthy sample folder (optional):** `D:\AI-Crop-Disease-Detection-Advisory\dataset\processed\test\Tomato_healthy\`
2. *(Optional pre-viva hardware check)* If you plan to demonstrate webcam capture (`Use Camera`) or report printing (`Print / Save Advisory Report`) during the demo, verify camera permission and OS print preview once in Chrome/Edge beforehand (these were not tested in automated headless QA).
3. Close any previously left-over terminal using port `8000`.

---

## 2. Launching the Application

Open **PowerShell** or **VS Code Terminal** in the project directory and run the launcher:

```powershell
cd D:\AI-Crop-Disease-Detection-Advisory
.\run_project.bat
```

Or launch directly with Uvicorn:

```powershell
D:\Anaconda\envs\myenv\python.exe -B -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

> **Wait ~2–3 seconds** until you see:
> `INFO:     MobileNetV2 model loaded successfully (15 classes, ...s).`  
> `INFO:     Uvicorn running on http://127.0.0.1:8000`

*(Keep this terminal window running in the background throughout the entire viva—do not close it!)*

---

## 3. Live Demo Walkthrough Script (~5–7 Minutes)

### Step A — Show System Readiness & Project Overview (`Diagnostics` Tab)
1. Open **Google Chrome** or **Microsoft Edge** and go to: `http://127.0.0.1:8000`
2. Point out the green header status pill showing **`Model Ready`**, proving FastAPI loaded `crop_disease_mobilenetv2.h5` successfully.
3. Point out the **Live System Snapshot** card showing live backend values (`3` crops, `15` classes, `94.44%` Test Accuracy, `20,624` Clean Dataset).
4. Scroll briefly down to **Supported Crops & 15 Disease Classes** and **About & Tech Stack**.

### Step B — Live Predictions Across All 3 Supported Crops
1. **Crop 1 — Tomato (`Tomato_Late_blight`):**
   - Drag and drop (or click **Browse Image**) an unseen test image from `dataset\processed\test\Tomato_Late_blight\`.
   - Show the instant image preview (`224×224`, filename & file size).
   - Click **`Predict Disease`** -> show the brief loading animation -> show **`Tomato` / `Late Blight` (`Diseased`, `Severity: Critical`)**, calibrated confidence bar, **Top 3 Predictions**, **Disease Symptoms**, **Advisory & Management**, **Prevention Recommendations**, **When to Consult an Agricultural Expert**, and the **Preliminary Prediction Disclaimer**.
2. **Crop 2 — Potato (`Potato___Early_blight` or `Potato___healthy`):**
   - Click the red **`×`** remove button cleanly, upload a Potato leaf, click **`Predict Disease`**, and show how both diseased (`Early Blight`) and `Healthy` statuses update dynamically.
3. **Crop 3 — Bell Pepper (`Pepper__bell___Bacterial_spot`):**
   - Upload a Bell Pepper leaf, run **`Predict Disease`**, and confirm real classification across the 3rd supported crop.

### Step C — Show Error Handling, OOD Rejection & Zero Fabricated Output *(Impresses Technical Examiners)*
- **Invalid File Test:** Try dropping any `.txt` file (e.g., `requirements.txt`) or corrupted file. Point out that client validation / FastAPI `HTTP 400` immediately rejects it with a clear red error banner and clears `#result-content` rather than inventing a fake result.
- **Non-Leaf / Selfie Guard Test (Optional):** Upload a selfie or solid/non-plant image and show that FastAPI's 4-signal OOD gate politely rejects it with `HTTP 422` (`OOD / Non-leaf`) instead of forcing a crop disease label.

### Step D — Show the Encyclopedia, Real Model Metrics & Dataset Tabs
1. Click **`Encyclopedia`** tab -> filter by **`Potato`** -> type **`Blight`** in search -> click a card to open the detailed advisory modal, then close with **`×`** or **`Esc`**.
2. Click **`Model Metrics`** tab -> show the `15×15` HTML5 `<canvas>` Confusion Matrix, Training & Validation Accuracy/Loss Curves, KPIs (`94.44%`, `99.58%`, `94.31%`), and 15-class table pulled live from `/model-info`.
3. Click **`Dataset`** tab -> show `20,624` clean images (`14,438 / 3,095 / 3,091`) and per-class split breakdown.

### Step E — Show Backend Swagger API Docs & Automated Tests
1. Open `http://127.0.0.1:8000/docs` in a browser tab and show interactive FastAPI endpoints (`GET /health`, `GET /classes`, `POST /predict`).
2. *(Optional)* In a second terminal while running, or after stopping uvicorn cleanly (`Ctrl+C`), run the test suite to prove automated verification:
   ```powershell
   D:\Anaconda\envs\myenv\python.exe -B -m unittest tests/test_api.py -v
   ```

---

## 4. Quick Troubleshooting During Demo

| Issue | Immediate Fix |
| :--- | :--- |
| Running plain `python ...` gives *"Python was not found / Access is denied"* | Always use the full Anaconda path: `D:\Anaconda\envs\myenv\python.exe` |
| Error: `[Errno 10048] only one usage of each socket address` (Port 8000 busy) | Run on another port cleanly: `D:\Anaconda\envs\myenv\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8080` and open `http://127.0.0.1:8080` |
| Header pill says **`Backend Offline`** | Ensure the `uvicorn` terminal window is running and refresh the browser (`Ctrl+R`). Never open via `file://` if CSS routes expect `/static/` — always visit `http://127.0.0.1:8000`. |
| TensorFlow DLL warning/startup delay | Wait 2–3 seconds after pressing Enter on `uvicorn` for TensorFlow to finish loading `crop_disease_mobilenetv2.h5`. |
