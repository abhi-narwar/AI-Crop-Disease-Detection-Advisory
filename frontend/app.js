/**
 * AgriCure — AI-Enabled Crop Disease Detection & Advisory System
 * Pure Vanilla JavaScript client connected strictly to the real FastAPI backend.
 * Zero simulated metrics or fallback predictions.
 */

const DEFAULT_DEV_API = "http://127.0.0.1:8000";
const ALLOWED_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp", ".bmp"];
const MAX_UPLOAD_BYTES = 15 * 1024 * 1024;

const state = {
  apiBase: window.location.protocol === "file:" ? DEFAULT_DEV_API : "",
  apiBaseResolved: false,
  selectedFile: null,
  lastPrediction: null,
  isPredicting: false,
  modelReady: false,
  cameraStream: null,
  classNamesOrder: [],
  advisoriesCache: null,
  advisoriesDisclaimer: "",
  knowledgeCropFilter: "all",
  analyticsLoaded: false,
  datasetLoaded: false,
};

// ---------------------------------------------------------------------------
// DOM Helpers, API Base Resolution & Error Handling
// ---------------------------------------------------------------------------
function byId(id) {
  return document.getElementById(id);
}

function getApiUrl(path) {
  const cleanPath = path.startsWith("/") ? path : `/${path}`;
  return `${state.apiBase}${cleanPath}`;
}

function updateBackendDocLinks() {
  if (!state.apiBase) return;
  document.querySelectorAll('a[href="/docs"], a[href="/health"], a[href="/classes"]').forEach((anchor) => {
    const rawHref = anchor.getAttribute("href");
    if (rawHref && rawHref.startsWith("/")) {
      anchor.setAttribute("href", getApiUrl(rawHref));
    }
  });
}

async function resolveApiBase() {
  if (state.apiBaseResolved) return state.apiBase;

  const params = new URLSearchParams(window.location.search);
  const override = (params.get("api") || "").trim();
  if (/^https?:\/\//i.test(override)) {
    state.apiBase = override.replace(/\/+$/, "");
    state.apiBaseResolved = true;
    updateBackendDocLinks();
    return state.apiBase;
  }

  if (window.location.protocol === "file:") {
    state.apiBase = DEFAULT_DEV_API;
    state.apiBaseResolved = true;
    updateBackendDocLinks();
    return state.apiBase;
  }

  // Try same-origin /health first (standard when FastAPI serves frontend/)
  try {
    const res = await fetch("/health", { cache: "no-store" });
    const ctype = res.headers.get("content-type") || "";
    if (res.ok && ctype.includes("application/json")) {
      state.apiBase = "";
      state.apiBaseResolved = true;
      return state.apiBase;
    }
  } catch {
    // Fall through to local dev FastAPI port probe
  }

  // Fallback for static dev servers (e.g. VS Code Live Server on :5500)
  for (const candidate of [DEFAULT_DEV_API, "http://localhost:8000"]) {
    try {
      const res = await fetch(`${candidate}/health`, { cache: "no-store" });
      const ctype = res.headers.get("content-type") || "";
      if (res.ok && ctype.includes("application/json")) {
        state.apiBase = candidate;
        state.apiBaseResolved = true;
        updateBackendDocLinks();
        return state.apiBase;
      }
    } catch {
      // Try next candidate
    }
  }

  // Keep empty same-origin if static port had same host, or default dev API if clearly non-8000 static port
  const staticPorts = new Set(["5500", "5501", "3000", "5173", "8080"]);
  state.apiBase = staticPorts.has(window.location.port) ? DEFAULT_DEV_API : "";
  state.apiBaseResolved = true;
  updateBackendDocLinks();
  return state.apiBase;
}

function escapeHtml(value) {
  if (value === null || value === undefined) return "";
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes < 0) return "";
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function showError(message) {
  const banner = byId("error-banner");
  const text = byId("error-banner-text");
  if (!banner || !text) return;
  text.textContent = message;
  banner.classList.remove("hidden");
}

function hideError() {
  const banner = byId("error-banner");
  if (banner) banner.classList.add("hidden");
}

function setWarningBanner(message) {
  const banner = byId("model-warning-banner");
  const text = byId("model-warning-text");
  if (!banner || !text) return;
  if (!message) {
    banner.classList.add("hidden");
    text.textContent = "";
    return;
  }
  text.textContent = message;
  banner.classList.remove("hidden");
}

function setSystemStatusBadge(mode, labelText) {
  const badge = byId("system-status-badge");
  const label = byId("system-status-label");
  if (!badge || !label) return;
  const modClass = mode ? ` ${mode}` : "";
  badge.className = `system-status${modClass}`;
  label.textContent = labelText;
}

async function apiFetchJson(path, options = {}) {
  await resolveApiBase();
  let response;
  try {
    response = await fetch(getApiUrl(path), options);
  } catch (networkErr) {
    const targetDisplay = state.apiBase || window.location.origin;
    const err = new Error(
      `Unable to reach the FastAPI backend at ${targetDisplay}. Start it with 'D:\\Anaconda\\envs\\myenv\\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000' and refresh.`
    );
    err.isNetworkError = true;
    err.cause = networkErr;
    throw err;
  }

  let payload = null;
  const contentType = response.headers.get("content-type") || "";
  if (contentType.includes("application/json")) {
    try {
      payload = await response.json();
    } catch {
      payload = null;
    }
  } else {
    const text = await response.text();
    if (text) {
      payload = { detail: text };
    }
  }

  if (!response.ok) {
    const detail =
      (payload && (payload.detail || payload.message || payload.error)) ||
      `Backend request failed with HTTP ${response.status}.`;
    const err = new Error(String(detail));
    err.status = response.status;
    throw err;
  }

  if (payload === null) {
    throw new Error("Backend returned a non-JSON or empty response.");
  }

  return payload;
}

function renderBulletList(elementId, items, fallbackText) {
  const listEl = byId(elementId);
  if (!listEl) return;
  listEl.innerHTML = "";
  const normalized = Array.isArray(items) && items.length > 0 ? items : [fallbackText];
  normalized.forEach((entry) => {
    const li = document.createElement("li");
    li.textContent = String(entry);
    listEl.appendChild(li);
  });
}

// ---------------------------------------------------------------------------
// Navigation & Tabs
// ---------------------------------------------------------------------------
function switchTab(tabId) {
  const targetPane = byId(tabId);
  if (!targetPane) return;

  document.querySelectorAll(".tab-pane").forEach((pane) => {
    pane.classList.toggle("active", pane.id === tabId);
  });

  document.querySelectorAll(".nav-btn").forEach((btn) => {
    const isMatch = btn.dataset.tab === tabId;
    btn.classList.toggle("active", isMatch);
    btn.setAttribute("aria-selected", isMatch ? "true" : "false");
  });

  const navLinks = byId("nav-links");
  const navToggle = byId("nav-toggle");
  if (navLinks) navLinks.classList.remove("open");
  if (navToggle) navToggle.setAttribute("aria-expanded", "false");

  if (tabId === "tab-knowledge") {
    loadKnowledgeBase();
  } else if (tabId === "tab-analytics") {
    loadAnalytics();
  } else if (tabId === "tab-dataset") {
    loadDatasetStats();
  }
}

function setupNavigation() {
  const navToggle = byId("nav-toggle");
  const navLinks = byId("nav-links");

  if (navToggle && navLinks) {
    navToggle.addEventListener("click", () => {
      const isOpen = navLinks.classList.toggle("open");
      navToggle.setAttribute("aria-expanded", isOpen ? "true" : "false");
    });
  }

  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (btn.dataset.tab) switchTab(btn.dataset.tab);
    });
  });

  document.querySelectorAll(".nav-anchor[data-jump-tab]").forEach((link) => {
    link.addEventListener("click", () => {
      const targetTab = link.dataset.jumpTab;
      if (targetTab) switchTab(targetTab);
    });
  });

  const heroEncyBtn = byId("btn-hero-encyclopedia");
  if (heroEncyBtn) {
    heroEncyBtn.addEventListener("click", () => switchTab("tab-knowledge"));
  }

  const closeErrBtn = byId("btn-close-error");
  if (closeErrBtn) {
    closeErrBtn.addEventListener("click", hideError);
  }
}

// ---------------------------------------------------------------------------
// Backend Health, Classes & Hero Snapshot
// ---------------------------------------------------------------------------
async function checkSystemHealth() {
  setSystemStatusBadge("status-checking", "Checking API...");

  try {
    const data = await apiFetchJson("/health");
    state.modelReady = Boolean(data.model_ready);

    if (data.status === "healthy" && data.model_ready) {
      setSystemStatusBadge("", "Model Ready");
      if (window.location.protocol === "file:") {
        setWarningBanner(
          `Opened via file:// — connected to FastAPI at ${state.apiBase}. Opening http://127.0.0.1:8000 directly is recommended.`
        );
      } else if (state.apiBase) {
        setWarningBanner(
          `Frontend running separately — API calls routed to ${state.apiBase}.`
        );
      } else {
        setWarningBanner("");
      }
    } else {
      setSystemStatusBadge("status-degraded", "Model Not Loaded");
      setWarningBanner(
        data.model_error ||
          "FastAPI server is online, but the MobileNetV2 model weights could not be loaded."
      );
    }
  } catch (err) {
    state.modelReady = false;
    setSystemStatusBadge("status-offline", "Backend Offline");
    setWarningBanner(err.message);
  }
}

async function loadClassesCatalog() {
  const grid = byId("supported-crops-grid");
  const filterRow = byId("knowledge-crop-filters");

  try {
    const data = await apiFetchJson("/classes");
    if (Array.isArray(data.classes)) {
      state.classNamesOrder = data.classes.map((c) => c.class_name);
    }

    const cropsCountEl = byId("hero-crops-count");
    const classesCountEl = byId("hero-classes-count");
    if (cropsCountEl && Array.isArray(data.crops)) {
      cropsCountEl.textContent = String(data.crops.length);
    }
    if (classesCountEl && data.total_classes !== undefined) {
      classesCountEl.textContent = String(data.total_classes);
    }

    if (grid && data.classes_by_crop) {
      grid.innerHTML = "";
      Object.entries(data.classes_by_crop).forEach(([cropName, items]) => {
        const card = document.createElement("article");
        card.className = "crop-card";

        const tagsHtml = items
          .map((item) => {
            const chipCls = item.is_healthy
              ? "class-chip class-chip-healthy"
              : "class-chip";
            return `<span class="${chipCls}">${escapeHtml(item.disease)}</span>`;
          })
          .join("");

        card.innerHTML = `
          <div class="crop-card-head">
            <h3 class="crop-card-title">${escapeHtml(cropName)}</h3>
            <span class="crop-count-pill">${items.length} classes</span>
          </div>
          <div class="crop-class-tags">${tagsHtml}</div>
        `;
        grid.appendChild(card);
      });
    }

    if (filterRow && Array.isArray(data.crops)) {
      filterRow.innerHTML = "";
      const allBtn = document.createElement("button");
      allBtn.type = "button";
      allBtn.className = `filter-pill ${state.knowledgeCropFilter === "all" ? "active" : ""}`;
      allBtn.dataset.crop = "all";
      allBtn.textContent = "All Crops";
      filterRow.appendChild(allBtn);

      data.crops.forEach((crop) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `filter-pill ${state.knowledgeCropFilter === crop ? "active" : ""}`;
        btn.dataset.crop = crop;
        btn.textContent = crop;
        filterRow.appendChild(btn);
      });

      filterRow.querySelectorAll(".filter-pill").forEach((pill) => {
        pill.addEventListener("click", () => {
          state.knowledgeCropFilter = pill.dataset.crop || "all";
          filterRow.querySelectorAll(".filter-pill").forEach((el) => {
            el.classList.toggle("active", el === pill);
          });
          renderKnowledgeGrid();
        });
      });
    }
  } catch (err) {
    if (grid) {
      grid.innerHTML = `<div class="muted-note">${escapeHtml(err.message)}</div>`;
    }
  }
}

async function loadHeroSnapshot() {
  const modelPromise = apiFetchJson("/model-info")
    .then((modelData) => {
      const accEl = byId("hero-test-acc");
      if (
        accEl &&
        modelData &&
        modelData.evaluated &&
        modelData.metrics &&
        typeof modelData.metrics.test_accuracy === "number"
      ) {
        accEl.textContent = `${(modelData.metrics.test_accuracy * 100).toFixed(2)}%`;
      }
    })
    .catch(() => {
      // Keep placeholder when offline
    });

  const datasetPromise = apiFetchJson("/dataset-stats")
    .then((dsData) => {
      const dsCountEl = byId("hero-dataset-count");
      if (
        dsCountEl &&
        dsData &&
        dsData.totals &&
        typeof dsData.totals.clean_unique === "number"
      ) {
        dsCountEl.textContent = Number(dsData.totals.clean_unique).toLocaleString();
      }
    })
    .catch(() => {
      // Keep placeholder when offline
    });

  await Promise.allSettled([modelPromise, datasetPromise]);
}

// ---------------------------------------------------------------------------
// Image Upload, Validation, Preview & Live Camera
// ---------------------------------------------------------------------------
function hasValidImageExtension(filename) {
  const lower = String(filename || "").toLowerCase();
  return ALLOWED_EXTENSIONS.some((ext) => lower.endsWith(ext));
}

function clearPredictionDisplay() {
  state.lastPrediction = null;
  setReportActionNote("");
  const resultPlaceholder = byId("result-placeholder");
  const resultContent = byId("result-content");
  const confValEl = byId("result-confidence-val");
  const confBarEl = byId("result-confidence-bar");
  const confProgressEl = byId("confidence-progressbar");
  const topContainer = byId("predictions-list");

  if (resultPlaceholder) resultPlaceholder.classList.remove("hidden");
  if (resultContent) resultContent.classList.add("hidden");
  if (confValEl) confValEl.textContent = "--%";
  if (confBarEl) confBarEl.style.width = "0%";
  if (confProgressEl) confProgressEl.setAttribute("aria-valuenow", "0");
  if (topContainer) topContainer.innerHTML = "";

  [
    "list-symptoms",
    "list-immediate-actions",
    "list-organic-control",
    "list-chemical-control",
    "list-prevention",
    "list-consult-expert",
  ].forEach((listId) => {
    const el = byId(listId);
    if (el) el.innerHTML = "";
  });
}

function setCorruptPreviewNotice(show) {
  const dropPreview = byId("dropzone-preview");
  const previewImg = byId("preview-image");
  if (!dropPreview || !previewImg) return;

  let notice = dropPreview.querySelector(".preview-corrupt-msg");
  if (show) {
    previewImg.classList.add("hidden");
    if (!notice) {
      notice = document.createElement("div");
      notice.className = "preview-corrupt-msg";
      notice.textContent =
        "Image preview unavailable (file appears empty or corrupted). Click Predict Disease to validate or remove it.";
      dropPreview.insertBefore(notice, dropPreview.firstChild);
    }
  } else {
    previewImg.classList.remove("hidden");
    if (notice) notice.remove();
  }
}

function handleSelectedFile(file) {
  if (!file || state.isPredicting) return;
  hideError();
  clearPredictionDisplay();

  if (file.size === 0) {
    clearSelectedImage();
    showError("Selected file is empty (0 bytes). Please choose a valid leaf image.");
    return;
  }

  const isImageMime = file.type && file.type.startsWith("image/");
  if (!isImageMime && !hasValidImageExtension(file.name)) {
    clearSelectedImage();
    showError(
      "Unsupported file format. Please choose a leaf photo in JPG, PNG, WEBP, or BMP format."
    );
    return;
  }

  if (file.size > MAX_UPLOAD_BYTES) {
    clearSelectedImage();
    showError(
      `Selected file (${formatBytes(file.size)}) exceeds the 15 MB upload limit.`
    );
    return;
  }

  state.selectedFile = file;

  const reader = new FileReader();
  reader.onload = (ev) => {
    const previewImg = byId("preview-image");
    const dropEmpty = byId("dropzone-empty");
    const dropPreview = byId("dropzone-preview");
    const nameEl = byId("preview-filename");
    const sizeEl = byId("preview-filesize");
    const analyzeBtn = byId("btn-analyze");

    if (previewImg) {
      setCorruptPreviewNotice(false);
      previewImg.onerror = () => setCorruptPreviewNotice(true);
      previewImg.onload = () => setCorruptPreviewNotice(false);
      previewImg.src = ev.target.result;
    }
    if (nameEl) nameEl.textContent = file.name || "leaf_photo.jpg";
    if (sizeEl) sizeEl.textContent = formatBytes(file.size);
    if (dropEmpty) dropEmpty.classList.add("hidden");
    if (dropPreview) dropPreview.classList.remove("hidden");
    if (analyzeBtn) analyzeBtn.disabled = false;
  };
  reader.readAsDataURL(file);
}

function clearSelectedImage() {
  if (state.isPredicting) return;
  state.selectedFile = null;
  const fileInput = byId("file-input");
  const previewImg = byId("preview-image");
  const dropEmpty = byId("dropzone-empty");
  const dropPreview = byId("dropzone-preview");
  const analyzeBtn = byId("btn-analyze");

  if (fileInput) fileInput.value = "";
  if (previewImg) {
    previewImg.onerror = null;
    previewImg.onload = null;
    previewImg.src = "";
  }
  setCorruptPreviewNotice(false);
  if (dropEmpty) dropEmpty.classList.remove("hidden");
  if (dropPreview) dropPreview.classList.add("hidden");
  if (analyzeBtn) analyzeBtn.disabled = true;
  clearPredictionDisplay();
  hideError();
}

function stopCameraStream() {
  if (state.cameraStream) {
    state.cameraStream.getTracks().forEach((track) => track.stop());
    state.cameraStream = null;
  }
  const modal = byId("camera-modal");
  if (modal) modal.classList.add("hidden");
}

function setupUploadAndCamera() {
  const dropzone = byId("dropzone");
  const fileInput = byId("file-input");
  const browseBtn = byId("btn-browse");
  const removeBtn = byId("btn-remove-image");
  const analyzeBtn = byId("btn-analyze");
  const cameraBtn = byId("btn-camera");
  const snapBtn = byId("btn-snap-photo");
  const closeCamBtn = byId("btn-close-camera");
  const copyReportBtn = byId("btn-copy-report");
  const downloadReportBtn = byId("btn-download-report");
  const printBtn = byId("btn-print-report");

  if (browseBtn && fileInput) {
    browseBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      fileInput.click();
    });
  }

  if (dropzone && fileInput) {
    dropzone.addEventListener("click", (e) => {
      if (e.target.closest("button")) return;
      if (!state.selectedFile) fileInput.click();
    });

    dropzone.addEventListener("keydown", (e) => {
      if ((e.key === "Enter" || e.key === " ") && !state.selectedFile) {
        e.preventDefault();
        fileInput.click();
      }
    });

    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });

    dropzone.addEventListener("dragleave", () => {
      dropzone.classList.remove("dragover");
    });

    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      const files = e.dataTransfer && e.dataTransfer.files;
      if (files && files.length > 0) {
        handleSelectedFile(files[0]);
      }
    });

    fileInput.addEventListener("change", (e) => {
      const files = e.target.files;
      if (files && files.length > 0) {
        handleSelectedFile(files[0]);
      }
    });
  }

  if (removeBtn) {
    removeBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      clearSelectedImage();
    });
  }

  if (analyzeBtn) {
    analyzeBtn.addEventListener("click", runPrediction);
  }

  if (cameraBtn) {
    cameraBtn.addEventListener("click", async () => {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        showError("Live camera capture is not supported in this browser. Please upload an image file.");
        return;
      }
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "environment" },
        });
        state.cameraStream = stream;
        const video = byId("camera-stream");
        const modal = byId("camera-modal");
        if (snapBtn) snapBtn.disabled = true;
        if (modal) modal.classList.remove("hidden");
        if (video) {
          video.srcObject = stream;
          const enableSnapWhenReady = () => {
            if (video.videoWidth > 0 && video.videoHeight > 0 && snapBtn) {
              snapBtn.disabled = false;
            }
          };
          video.onloadedmetadata = () => {
            video.play().catch(() => {});
            enableSnapWhenReady();
          };
          video.onplaying = enableSnapWhenReady;
          setTimeout(enableSnapWhenReady, 400);
        }
      } catch (err) {
        showError(`Camera access unavailable: ${err.message}`);
      }
    });
  }

  if (snapBtn) {
    snapBtn.addEventListener("click", () => {
      const video = byId("camera-stream");
      if (!video || !video.videoWidth || !video.videoHeight) {
        showError("Camera preview is still initializing. Wait a moment for the video frame and try capturing again.");
        return;
      }
      const canvas = document.createElement("canvas");
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      canvas.getContext("2d").drawImage(video, 0, 0);
      canvas.toBlob(
        (blob) => {
          if (blob) {
            const file = new File([blob], "leaf_capture.jpg", { type: "image/jpeg" });
            handleSelectedFile(file);
          }
          stopCameraStream();
        },
        "image/jpeg",
        0.92
      );
    });
  }

  if (closeCamBtn) {
    closeCamBtn.addEventListener("click", stopCameraStream);
  }

  if (copyReportBtn) {
    copyReportBtn.addEventListener("click", copyAdvisoryReport);
  }

  if (downloadReportBtn) {
    downloadReportBtn.addEventListener("click", downloadAdvisoryReport);
  }

  if (printBtn) {
    printBtn.addEventListener("click", handlePrintReport);
  }
}

function setReportActionNote(message, isWarning = false) {
  const noteEl = byId("report-action-note");
  if (!noteEl) return;
  if (!message) {
    noteEl.textContent = "";
    noteEl.className = "report-action-note hidden";
    return;
  }
  noteEl.textContent = message;
  noteEl.className = isWarning ? "report-action-note is-warning" : "report-action-note";
}

function collectAdvisoryPayloadForExport() {
  const data = state.lastPrediction;
  if (!data || !data.prediction) return null;
  const pred = data.prediction || {};
  const adv = data.advisory || {};
  const crop = data.crop || pred.crop || adv.crop || "Unknown Crop";
  const condition =
    pred.condition ||
    data.disease ||
    adv.disease_name ||
    adv.condition ||
    pred.display_name ||
    "Unknown Condition";
  const confPct = Math.max(
    0,
    Math.min(
      100,
      Number(
        data.confidence_percent ??
          pred.confidence_percent ??
          (typeof pred.confidence === "number" ? pred.confidence * 100 : 0)
      )
    )
  );
  const top3 = (Array.isArray(data.top_predictions) ? data.top_predictions.slice(0, 3) : []).map(
    (item, idx) => {
      const pct = Math.max(
        0,
        Math.min(
          100,
          Number(
            item.confidence_percent ??
              (typeof item.confidence === "number" ? item.confidence * 100 : 0)
          )
        )
      );
      const name = item.disease || item.condition || item.display_name || item.class_name;
      return `${idx + 1}. ${item.crop ? `${item.crop} - ` : ""}${name} (${pct.toFixed(2)}%)`;
    }
  );
  return {
    crop,
    condition,
    scientificName: pred.scientific_name || adv.scientific_name || "",
    isHealthy: Boolean(pred.is_healthy ?? adv.is_healthy),
    severity: pred.severity || adv.severity || "Unknown",
    pathogen: pred.pathogen || adv.pathogen_type || "Plant Leaf",
    confidencePct: confPct.toFixed(2),
    reliability: pred.reliability || "",
    summary: adv.short_description || adv.summary || "",
    top3,
    symptoms: adv.visible_symptoms || adv.visual_symptoms || [],
    management: adv.management_recommendations || adv.immediate_actions || [],
    organic: adv.organic_control || [],
    chemical: adv.chemical_control || [],
    prevention: adv.prevention_measures || adv.preventive_measures || [],
    consultExpert: adv.when_to_consult_expert || [],
    disclaimer: [adv.disclaimer || data.disclaimer, adv.confidence_note].filter(Boolean).join(" "),
    fileName: (state.selectedFile && state.selectedFile.name) || "leaf_sample.jpg",
    generatedAt: new Date().toLocaleString(),
  };
}

function buildAdvisoryPlainText(report) {
  const sec = (title, items) =>
    `${title}:\n` + (items.length ? items.map((x) => `  - ${x}`).join("\n") : "  - N/A");
  return [
    "AgriCure AI - Crop Disease Advisory Report",
    `Generated: ${report.generatedAt}`,
    `Uploaded Image: ${report.fileName}`,
    `Crop: ${report.crop} | Condition: ${report.condition}${report.scientificName ? ` (${report.scientificName})` : ""}`,
    `Status: ${report.isHealthy ? "Healthy" : "Diseased"} | Severity: ${report.severity} | Pathogen: ${report.pathogen}`,
    `Confidence: ${report.confidencePct}%${report.reliability ? ` (${report.reliability})` : ""}`,
    `Top 3 Candidates: ${report.top3.join(" | ")}`,
    report.summary ? `\nSummary: ${report.summary}` : "",
    `\n${sec("Disease Symptoms", report.symptoms)}`,
    `\n${sec("Disease Advisory & Management", report.management)}`,
    `\n${sec("Non-Chemical & Biological Options", report.organic)}`,
    `\n${sec("Safe Crop Protection Guidance", report.chemical)}`,
    `\n${sec("Prevention Recommendations", report.prevention)}`,
    `\n${sec("When to Consult an Agricultural Expert", report.consultExpert)}`,
    `\nPreliminary Prediction Disclaimer: ${report.disclaimer}`,
  ]
    .filter(Boolean)
    .join("\n");
}

function buildAdvisoryHtmlDocument(report) {
  const listHtml = (items) =>
    items.length
      ? `<ul>${items.map((x) => `<li>${escapeHtml(x)}</li>`).join("")}</ul>`
      : "<p>No additional notes.</p>";
  const previewImg = byId("preview-image");
  const imgSrc =
    previewImg && previewImg.src && previewImg.src.startsWith("data:image/")
      ? `<img src="${escapeHtml(previewImg.src)}" alt="Leaf sample" style="max-width:220px;border-radius:8px;border:1px solid #d1e7d6;margin-top:8px;" />`
      : "";
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>AgriCure AI Advisory Report - ${escapeHtml(report.crop)} ${escapeHtml(report.condition)}</title>
<style>
  body { font-family: system-ui, -apple-system, Segoe UI, sans-serif; color: #1b2e21; margin: 28px; line-height: 1.5; }
  .header { border-bottom: 2px solid #15803d; padding-bottom: 12px; margin-bottom: 18px; }
  .title { color: #14532d; margin: 0; font-size: 22px; }
  .meta { color: #4b6354; font-size: 13px; margin-top: 4px; }
  .box { border: 1px solid #d1e7d6; border-radius: 10px; padding: 14px 16px; margin-bottom: 14px; background: #fbfefc; }
  .box h3 { margin: 0 0 8px; color: #14532d; font-size: 15px; }
  .warn { background: #fffbeb; border: 1px solid #fde68a; color: #78350f; }
  ul { margin: 6px 0 0 18px; padding: 0; }
  li { margin-bottom: 4px; }
</style>
</head>
<body>
  <div class="header">
    <h1 class="title">AgriCure AI - Crop Disease Detection &amp; Advisory Report</h1>
    <div class="meta">Generated: ${escapeHtml(report.generatedAt)} | Sample: ${escapeHtml(report.fileName)}</div>
  </div>
  <div class="box">
    <h3>Diagnosis Summary</h3>
    <p><strong>Crop:</strong> ${escapeHtml(report.crop)} | <strong>Condition:</strong> ${escapeHtml(report.condition)}${report.scientificName ? ` (<em>${escapeHtml(report.scientificName)}</em>)` : ""}</p>
    <p><strong>Status:</strong> ${report.isHealthy ? "Healthy" : "Diseased"} | <strong>Severity:</strong> ${escapeHtml(report.severity)} | <strong>Pathogen:</strong> ${escapeHtml(report.pathogen)}</p>
    <p><strong>Calibrated Confidence:</strong> ${escapeHtml(report.confidencePct)}% ${report.reliability ? `(${escapeHtml(report.reliability)})` : ""}</p>
    <p><strong>Top 3 Predictions:</strong> ${escapeHtml(report.top3.join(" | "))}</p>
    ${report.summary ? `<p>${escapeHtml(report.summary)}</p>` : ""}
    ${imgSrc}
  </div>
  <div class="box"><h3>Disease Symptoms</h3>${listHtml(report.symptoms)}</div>
  <div class="box"><h3>Disease Advisory &amp; Management</h3>${listHtml(report.management)}</div>
  <div class="box"><h3>Non-Chemical &amp; Biological Options</h3>${listHtml(report.organic)}</div>
  <div class="box"><h3>Safe Crop Protection Guidance</h3>${listHtml(report.chemical)}</div>
  <div class="box"><h3>Prevention Recommendations</h3>${listHtml(report.prevention)}</div>
  <div class="box"><h3>When to Consult an Agricultural Expert</h3>${listHtml(report.consultExpert)}</div>
  <div class="box warn"><strong>Preliminary Prediction Disclaimer:</strong> ${escapeHtml(report.disclaimer)}</div>
</body>
</html>`;
}

function downloadAdvisoryReport() {
  const report = collectAdvisoryPayloadForExport();
  if (!report) {
    setReportActionNote("Run Predict Disease on a leaf image first to save a report.", true);
    return false;
  }
  const safeSlug = `${report.crop}_${report.condition}`
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "");
  const fileName = `AgriCure_Report_${safeSlug || "advisory"}.html`;
  const html = buildAdvisoryHtmlDocument(report);
  const blob = new Blob([html], { type: "text/html;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = fileName;
  anchor.style.display = "none";
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
  setReportActionNote(`Saved HTML report (${fileName}). Open it in Chrome/Edge to print or save as PDF.`);
  return true;
}

async function copyAdvisoryReport() {
  const report = collectAdvisoryPayloadForExport();
  if (!report) {
    setReportActionNote("Run Predict Disease on a leaf image first to copy a report.", true);
    return;
  }
  const text = buildAdvisoryPlainText(report);
  try {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      await navigator.clipboard.writeText(text);
    } else {
      throw new Error("Clipboard API unavailable");
    }
    setReportActionNote("Copied complete disease advisory report to clipboard.");
  } catch (_) {
    try {
      const ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.opacity = "0";
      document.body.appendChild(ta);
      ta.select();
      const ok = document.execCommand("copy");
      ta.remove();
      setReportActionNote(
        ok ? "Copied complete disease advisory report to clipboard." : "Could not access clipboard in this preview.",
        !ok
      );
    } catch (e) {
      setReportActionNote(`Copy failed: ${e.message}`, true);
    }
  }
}

function handlePrintReport() {
  const report = collectAdvisoryPayloadForExport();
  if (!report) {
    setReportActionNote("Run Predict Disease on a leaf image first to print or save a report.", true);
    return;
  }
  let printTriggered = false;
  const onBeforePrint = () => {
    printTriggered = true;
  };
  window.addEventListener("beforeprint", onBeforePrint, { once: true });
  try {
    window.print();
  } catch (_) {
    printTriggered = false;
  }
  setTimeout(() => {
    window.removeEventListener("beforeprint", onBeforePrint);
    if (!printTriggered) {
      downloadAdvisoryReport();
      setReportActionNote(
        "VS Code Simple Browser blocks native print dialogs (window.print). Downloaded an HTML report instead — or open http://127.0.0.1:8000 in Chrome/Edge to Print / Save PDF.",
        true
      );
    }
  }, 150);
}

// ---------------------------------------------------------------------------
// Real FastAPI Prediction (POST /predict?top_k=3)
// ---------------------------------------------------------------------------
async function runPrediction() {
  if (state.isPredicting) return;
  if (!state.selectedFile) {
    showError("Please upload or drop a leaf image before predicting.");
    return;
  }

  hideError();
  clearPredictionDisplay();
  state.isPredicting = true;

  const overlay = byId("loading-overlay");
  const analyzeBtn = byId("btn-analyze");
  const analyzeLabel = byId("btn-analyze-label");
  const removeBtn = byId("btn-remove-image");

  if (overlay) overlay.classList.remove("hidden");
  if (analyzeBtn) analyzeBtn.disabled = true;
  if (removeBtn) removeBtn.disabled = true;
  if (analyzeLabel) analyzeLabel.textContent = "Predicting...";

  try {
    const formData = new FormData();
    formData.append("file", state.selectedFile);

    const data = await apiFetchJson("/predict?top_k=3", {
      method: "POST",
      body: formData,
    });

    if (!data || !data.prediction || !data.advisory || !Array.isArray(data.top_predictions)) {
      throw new Error("Incomplete prediction response received from backend.");
    }

    if (!state.modelReady) {
      state.modelReady = true;
      setSystemStatusBadge("", "Model Ready");
      setWarningBanner("");
    }

    renderPredictionResult(data);
  } catch (err) {
    clearPredictionDisplay();
    if (err.isNetworkError) {
      state.modelReady = false;
      setSystemStatusBadge("status-offline", "Backend Offline");
      setWarningBanner(err.message);
    }
    showError(err.message);
  } finally {
    state.isPredicting = false;
    if (overlay) overlay.classList.add("hidden");
    if (analyzeBtn) analyzeBtn.disabled = !state.selectedFile;
    if (removeBtn) removeBtn.disabled = false;
    if (analyzeLabel) analyzeLabel.textContent = "Predict Disease";
  }
}

function renderPredictionResult(data) {
  state.lastPrediction = data;
  setReportActionNote("");
  const placeholder = byId("result-placeholder");
  const content = byId("result-content");
  if (placeholder) placeholder.classList.add("hidden");
  if (content) content.classList.remove("hidden");

  const pred = data.prediction || {};
  const adv = data.advisory || {};

  const crop = data.crop || pred.crop || adv.crop || "Unknown Crop";
  const condition =
    pred.condition ||
    data.disease ||
    adv.disease_name ||
    adv.condition ||
    pred.display_name ||
    "Unknown Condition";
  const isHealthy = Boolean(pred.is_healthy ?? adv.is_healthy);
  const severity = pred.severity || adv.severity || (isHealthy ? "None" : "Unknown");
  const pathogen = pred.pathogen || adv.pathogen_type || "Plant Leaf";
  const sciName = pred.scientific_name || adv.scientific_name || "";

  const confidenceVal = Number(
    data.confidence_percent ??
      pred.confidence_percent ??
      (typeof pred.confidence === "number" ? pred.confidence * 100 : 0)
  );
  const clampedPct = Math.max(0, Math.min(100, confidenceVal));

  const badgeCrop = byId("badge-crop");
  const badgeStatus = byId("badge-status");
  const badgeSeverity = byId("badge-severity");
  const badgePathogen = byId("badge-pathogen");

  if (badgeCrop) badgeCrop.textContent = crop;
  if (badgeStatus) {
    badgeStatus.textContent = isHealthy ? "Healthy" : "Diseased";
    badgeStatus.className = `badge ${isHealthy ? "badge-healthy" : "badge-diseased"}`;
  }
  if (badgeSeverity) {
    const sevSlug = String(severity).toLowerCase().replace(/[^a-z0-9_-]/g, "");
    badgeSeverity.textContent = `Severity: ${severity}`;
    badgeSeverity.className = `badge badge-severity-${sevSlug}`;
  }
  if (badgePathogen) badgePathogen.textContent = pathogen;

  const titleEl = byId("result-condition-name");
  const sciEl = byId("result-scientific-name");
  const descEl = byId("result-short-description");
  if (titleEl) titleEl.textContent = condition;
  if (sciEl) {
    sciEl.textContent = sciName;
    sciEl.classList.toggle("hidden", !sciName);
  }
  if (descEl) descEl.textContent = adv.short_description || adv.summary || "";

  const confValEl = byId("result-confidence-val");
  const confBarEl = byId("result-confidence-bar");
  const confProgressEl = byId("confidence-progressbar");
  const relEl = byId("result-reliability");

  if (confValEl) confValEl.textContent = `${clampedPct.toFixed(2)}%`;
  if (confBarEl) confBarEl.style.width = `${clampedPct}%`;
  if (confProgressEl) confProgressEl.setAttribute("aria-valuenow", clampedPct.toFixed(1));
  if (relEl) relEl.textContent = pred.reliability || "";

  const modelTagEl = document.querySelector(".confidence-footer .model-tag");
  if (modelTagEl) {
    if (pred.calibrated && pred.temperature) {
      modelTagEl.textContent = `Model: MobileNetV2 (224x224 RGB, T=${Number(pred.temperature).toFixed(2)})`;
    } else {
      modelTagEl.textContent = "Model: MobileNetV2 (224x224 RGB)";
    }
  }

  // Top 3 predictions
  const topContainer = byId("predictions-list");
  if (topContainer) {
    const topList = Array.isArray(data.top_predictions)
      ? data.top_predictions.slice(0, 3)
      : [];
    topContainer.innerHTML = "";
    topList.forEach((item, index) => {
      const pct = Math.max(
        0,
        Math.min(
          100,
          Number(
            item.confidence_percent ??
              (typeof item.confidence === "number" ? item.confidence * 100 : 0)
          )
        )
      );
      const diseaseLabel = item.disease || item.condition;
      const labelText = diseaseLabel
        ? `${index + 1}. ${item.crop ? `${item.crop} — ` : ""}${diseaseLabel}`
        : `${index + 1}. ${item.display_name || item.class_name}`;
      const row = document.createElement("div");
      row.className = "prediction-row";
      row.innerHTML = `
        <span class="pred-name">${escapeHtml(labelText)}</span>
        <div class="pred-bar-wrap">
          <div class="pred-bar-inner" style="width: ${pct.toFixed(2)}%;"></div>
        </div>
        <span class="pred-score">${pct.toFixed(2)}%</span>
      `;
      topContainer.appendChild(row);
    });
  }

  renderBulletList(
    "list-symptoms",
    adv.visible_symptoms || adv.visual_symptoms,
    "No visible disease lesions detected."
  );
  renderBulletList(
    "list-immediate-actions",
    adv.management_recommendations || adv.immediate_actions,
    "Continue routine field monitoring."
  );
  renderBulletList(
    "list-organic-control",
    adv.organic_control,
    "Follow standard sanitation and crop rotation."
  );
  renderBulletList(
    "list-chemical-control",
    adv.chemical_control,
    "Consult an authorized local agronomist before any chemical application."
  );
  renderBulletList(
    "list-prevention",
    adv.prevention_measures || adv.preventive_measures,
    "Maintain clean seedlings, airflow, and balanced watering."
  );
  renderBulletList(
    "list-consult-expert",
    adv.when_to_consult_expert,
    "Consult a local agricultural extension officer if symptoms spread rapidly."
  );

  const disclaimerEl = byId("advisory-disclaimer-text");
  if (disclaimerEl) {
    const notes = [adv.disclaimer || data.disclaimer, adv.confidence_note].filter(Boolean);
    disclaimerEl.textContent = notes.join(" ");
  }
}

// ---------------------------------------------------------------------------
// Encyclopedia Tab & Advisory Detail Modal
// ---------------------------------------------------------------------------
async function loadKnowledgeBase() {
  const grid = byId("encyclopedia-grid");
  if (!grid) return;

  if (state.advisoriesCache) {
    renderKnowledgeGrid();
    return;
  }

  grid.innerHTML = `<div class="muted-note">Loading disease advisories from FastAPI...</div>`;
  try {
    const data = await apiFetchJson("/advisories");
    state.advisoriesCache = Object.values(data.advisories || {});
    state.advisoriesDisclaimer = data.disclaimer || "";
    renderKnowledgeGrid();
  } catch (err) {
    grid.innerHTML = `<div class="muted-note">${escapeHtml(err.message)}</div>`;
  }
}

function renderKnowledgeGrid() {
  const grid = byId("encyclopedia-grid");
  if (!grid || !Array.isArray(state.advisoriesCache)) return;

  const query = ((byId("knowledge-search") && byId("knowledge-search").value) || "")
    .trim()
    .toLowerCase();

  const filtered = state.advisoriesCache.filter((item) => {
    const cropMatch =
      state.knowledgeCropFilter === "all" || item.crop === state.knowledgeCropFilter;
    if (!cropMatch) return false;
    if (!query) return true;

    const haystack = [
      item.crop,
      item.disease_name,
      item.condition,
      item.display_name,
      item.pathogen_type,
      item.scientific_name,
      item.short_description,
      ...(item.visible_symptoms || []),
    ]
      .filter(Boolean)
      .join(" ")
      .toLowerCase();
    return haystack.includes(query);
  });

  if (filtered.length === 0) {
    grid.innerHTML = `<div class="muted-note">No matching crop conditions found.</div>`;
    return;
  }

  grid.innerHTML = "";
  filtered.forEach((item) => {
    const card = document.createElement("article");
    card.className = "ency-card";
    card.tabIndex = 0;
    const isHealthy = Boolean(item.is_healthy);
    const sevSlug = String(item.severity || "none")
      .toLowerCase()
      .replace(/[^a-z0-9_-]/g, "");

    card.innerHTML = `
      <div>
        <div class="ency-badges">
          <span class="badge badge-crop">${escapeHtml(item.crop)}</span>
          <span class="badge ${isHealthy ? "badge-healthy" : "badge-diseased"}">${
            isHealthy ? "Healthy" : "Diseased"
          }</span>
          <span class="badge badge-severity-${sevSlug}">${escapeHtml(
      item.severity || "None"
    )}</span>
        </div>
        <h3 class="ency-title">${escapeHtml(item.disease_name || item.condition || item.display_name)}</h3>
        <span class="ency-scientific">${escapeHtml(item.scientific_name || item.pathogen_type || "")}</span>
        <p class="ency-desc">${escapeHtml(item.short_description || item.summary || "")}</p>
      </div>
      <div class="ency-meta">
        <span>${escapeHtml(item.pathogen_type || "Leaf Condition")}</span>
        <span class="ency-link">View Advisory &rarr;</span>
      </div>
    `;

    card.addEventListener("click", () => openAdvisoryModal(item));
    card.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        openAdvisoryModal(item);
      }
    });
    grid.appendChild(card);
  });
}

function buildModalSection(title, items) {
  if (!Array.isArray(items) || items.length === 0) return "";
  const listItems = items.map((x) => `<li>${escapeHtml(x)}</li>`).join("");
  return `
    <div class="modal-section">
      <h4>${escapeHtml(title)}</h4>
      <ul class="advisory-list">${listItems}</ul>
    </div>
  `;
}

function openAdvisoryModal(item) {
  const modal = byId("advisory-modal");
  const title = byId("modal-condition-title");
  const sci = byId("modal-scientific-name");
  const body = byId("modal-body-content");
  if (!modal || !title || !body) return;

  title.textContent = `${item.crop} — ${item.disease_name || item.condition}`;
  if (sci) {
    sci.textContent = item.scientific_name || item.pathogen_type || "";
  }

  const disclaimerText = item.disclaimer || state.advisoriesDisclaimer;
  body.innerHTML = `
    <p class="condition-summary">${escapeHtml(item.short_description || item.summary || "")}</p>
    ${buildModalSection("Visible Symptoms", item.visible_symptoms || item.visual_symptoms)}
    ${buildModalSection("Favorable Conditions", item.favorable_conditions)}
    ${buildModalSection("Prevention Measures", item.prevention_measures || item.preventive_measures)}
    ${buildModalSection("Management Recommendations", item.management_recommendations || item.immediate_actions)}
    ${buildModalSection("Organic & Cultural Care", item.organic_control)}
    ${buildModalSection("Safe Chemical Guidance", item.chemical_control)}
    ${buildModalSection("When to Consult an Expert", item.when_to_consult_expert)}
    ${
      disclaimerText
        ? `<div class="disclaimer-box"><strong>Important Notice:</strong> ${escapeHtml(
            disclaimerText
          )}</div>`
        : ""
    }
  `;

  modal.classList.remove("hidden");
}

function setupKnowledgeAndModal() {
  const searchInput = byId("knowledge-search");
  if (searchInput) {
    searchInput.addEventListener("input", renderKnowledgeGrid);
  }

  const closeModalBtn = byId("btn-close-modal");
  const advisoryModal = byId("advisory-modal");

  if (closeModalBtn && advisoryModal) {
    closeModalBtn.addEventListener("click", () => advisoryModal.classList.add("hidden"));
    advisoryModal.addEventListener("click", (e) => {
      if (e.target === advisoryModal) advisoryModal.classList.add("hidden");
    });
  }

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (advisoryModal) advisoryModal.classList.add("hidden");
      stopCameraStream();
    }
  });
}

// ---------------------------------------------------------------------------
// Model Analytics & Light-Theme Canvas Charts
// ---------------------------------------------------------------------------
function showAnalyticsPendingMessage(message) {
  const pendingBanner = byId("analytics-pending-banner");
  if (!pendingBanner) return;
  const msgSpan = pendingBanner.querySelector(".alert-body span");
  if (msgSpan && message) {
    msgSpan.textContent = message;
  }
  pendingBanner.classList.remove("hidden");
}

function formatShortClassLabel(label) {
  return String(label)
    .replace(/^Pepper__?bell___/i, "Pepper: ")
    .replace(/^Pepper,_bell___/i, "Pepper: ")
    .replace(/^Potato___/i, "Potato: ")
    .replace(/^Tomato_+/i, "Tomato: ")
    .replace(/Spider_mites_Two_spotted_spider_mite/i, "Spider Mites")
    .replace(/Tomato_YellowLeaf__Curl_Virus/i, "Yellow Leaf Curl")
    .replace(/Tomato_mosaic_virus/i, "Mosaic Virus")
    .replace(/_/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

async function loadAnalytics() {
  if (state.analyticsLoaded) return;

  const subtitle = byId("analytics-subtitle");
  const pendingBanner = byId("analytics-pending-banner");

  try {
    const data = await apiFetchJson("/model-info");

    if (subtitle) {
      subtitle.textContent = `${data.model_name || "MobileNetV2"} · Input ${
        data.input_shape ? data.input_shape.join("×") : "224×224×3"
      } · ${data.num_classes || 15} classes`;
    }

    if (!data.evaluated || !data.metrics) {
      showAnalyticsPendingMessage();
      return;
    }

    state.analyticsLoaded = true;
    if (pendingBanner) pendingBanner.classList.add("hidden");
    const m = data.metrics;

    const kpiTop1 = byId("kpi-top1-acc");
    const kpiTop3 = byId("kpi-top3-acc");
    const kpiF1 = byId("kpi-macro-f1");
    const kpiPrec = byId("kpi-precision");

    if (kpiTop1 && typeof m.test_accuracy === "number") {
      kpiTop1.textContent = `${(m.test_accuracy * 100).toFixed(2)}%`;
    }
    if (kpiTop3 && typeof m.top3_accuracy === "number") {
      kpiTop3.textContent = `${(m.top3_accuracy * 100).toFixed(2)}%`;
    }
    if (kpiF1 && typeof m.macro_f1 === "number") {
      kpiF1.textContent = `${(m.macro_f1 * 100).toFixed(2)}%`;
    }
    if (kpiPrec && typeof m.macro_precision === "number") {
      kpiPrec.textContent = `${(m.macro_precision * 100).toFixed(2)}%`;
    }

    const ignoreKeys = new Set(["accuracy", "macro avg", "weighted avg"]);
    const reportLabels = Object.keys(m.classification_report || {}).filter(
      (k) => !ignoreKeys.has(k)
    );
    const cmLabels =
      state.classNamesOrder.length > 0 ? state.classNamesOrder : reportLabels;

    if (m.confusion_matrix) {
      const cmPh = byId("cm-placeholder");
      const cmCanvas = byId("canvas-confusion-matrix");
      if (cmPh) cmPh.classList.add("hidden");
      if (cmCanvas) {
        cmCanvas.classList.remove("hidden");
        renderConfusionMatrixCanvas(cmCanvas, m.confusion_matrix, cmLabels);
      }
    }

    if (m.history && Array.isArray(m.history.accuracy) && m.history.accuracy.length > 0) {
      const thPh = byId("th-placeholder");
      const thCanvas = byId("canvas-training-curves");
      if (thPh) thPh.classList.add("hidden");
      if (thCanvas) {
        thCanvas.classList.remove("hidden");
        renderTrainingCurvesCanvas(thCanvas, m.history);
      }
    }

    renderMetricsTable(m.classification_report);
  } catch (err) {
    showAnalyticsPendingMessage(err.message);
  }
}

function renderMetricsTable(report) {
  const tbody = byId("metrics-table-body");
  if (!tbody || !report) return;

  const ignoreKeys = new Set(["accuracy", "macro avg", "weighted avg"]);
  const rows = Object.entries(report).filter(
    ([key, val]) => !ignoreKeys.has(key) && val && typeof val === "object"
  );

  if (rows.length === 0) return;

  tbody.innerHTML = rows
    .map(([clsName, scores]) => {
      const p = Number(scores.precision || 0) * 100;
      const r = Number(scores.recall || 0) * 100;
      const f = Number(scores["f1-score"] || 0) * 100;
      const sup = scores.support ?? "--";
      return `
        <tr>
          <td><strong>${escapeHtml(clsName)}</strong></td>
          <td>${p.toFixed(2)}%</td>
          <td>${r.toFixed(2)}%</td>
          <td>${f.toFixed(2)}%</td>
          <td>${escapeHtml(sup)}</td>
        </tr>
      `;
    })
    .join("");
}

function renderConfusionMatrixCanvas(canvas, matrixData, fallbackLabels = []) {
  const matrix = Array.isArray(matrixData)
    ? matrixData
    : matrixData && Array.isArray(matrixData.matrix)
      ? matrixData.matrix
      : [];
  const rawLabels =
    matrixData && Array.isArray(matrixData.labels) && matrixData.labels.length > 0
      ? matrixData.labels
      : fallbackLabels.length > 0
        ? fallbackLabels
        : matrix.map((_, idx) => `Class ${idx}`);

  const n = Math.min(matrix.length, rawLabels.length);
  if (n === 0) return;

  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;

  ctx.fillStyle = "#FFFFFF";
  ctx.fillRect(0, 0, W, H);

  const marginLeft = 182;
  const marginTop = 26;
  const marginRight = 16;
  const marginBottom = 148;
  const gridW = W - marginLeft - marginRight;
  const gridH = H - marginTop - marginBottom;
  const cellW = gridW / n;
  const cellH = gridH / n;

  for (let i = 0; i < n; i++) {
    const row = matrix[i] || [];
    const rowSum = row.reduce((acc, v) => acc + Number(v || 0), 0) || 1;
    for (let j = 0; j < n; j++) {
      const val = Number(row[j] || 0);
      const ratio = val / rowSum;
      const x = marginLeft + j * cellW;
      const y = marginTop + i * cellH;

      if (i === j) {
        const alpha = 0.14 + ratio * 0.78;
        ctx.fillStyle = `rgba(21, 128, 61, ${alpha.toFixed(3)})`;
      } else if (val > 0) {
        const alpha = 0.18 + Math.min(0.75, ratio * 2.5);
        ctx.fillStyle = `rgba(220, 38, 38, ${alpha.toFixed(3)})`;
      } else {
        ctx.fillStyle = "#F6FAF7";
      }

      ctx.fillRect(x, y, cellW, cellH);
      ctx.strokeStyle = "#DCE9E0";
      ctx.lineWidth = 1;
      ctx.strokeRect(x, y, cellW, cellH);

      if (val > 0) {
        ctx.fillStyle = i === j && ratio > 0.55 ? "#FFFFFF" : "#0F2418";
        ctx.font = "600 10.5px Segoe UI, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(val), x + cellW / 2, y + cellH / 2);
      }
    }
  }

  // Row labels (Actual)
  ctx.fillStyle = "#335240";
  ctx.font = "500 10.5px Segoe UI, sans-serif";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let i = 0; i < n; i++) {
    ctx.fillText(
      formatShortClassLabel(rawLabels[i]),
      marginLeft - 8,
      marginTop + i * cellH + cellH / 2
    );
  }

  // Column labels (Predicted, rotated)
  ctx.textAlign = "right";
  for (let j = 0; j < n; j++) {
    ctx.save();
    ctx.translate(marginLeft + j * cellW + cellW / 2, marginTop + gridH + 10);
    ctx.rotate(-Math.PI / 4);
    ctx.fillText(formatShortClassLabel(rawLabels[j]), 0, 0);
    ctx.restore();
  }
}

function renderTrainingCurvesCanvas(canvas, history) {
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;

  ctx.fillStyle = "#FFFFFF";
  ctx.fillRect(0, 0, W, H);

  const acc = history.accuracy || [];
  const valAcc = history.val_accuracy || [];
  const loss = history.loss || [];
  const valLoss = history.val_loss || [];
  const epochs = Math.max(acc.length, valAcc.length, 1);

  const padL = 54;
  const padR = 54;
  const padT = 36;
  const padB = 42;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  // Grid & axes
  ctx.strokeStyle = "#E4EEE7";
  ctx.lineWidth = 1;
  ctx.font = "11px Segoe UI, sans-serif";
  ctx.fillStyle = "#4A6655";

  for (let g = 0; g <= 5; g++) {
    const y = padT + (plotH * g) / 5;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(padL + plotW, y);
    ctx.stroke();

    const accTick = `${(100 - g * 20).toFixed(0)}%`;
    ctx.textAlign = "right";
    ctx.fillText(accTick, padL - 8, y + 4);
  }

  const maxLoss = Math.max(1.0, ...loss, ...valLoss);
  for (let g = 0; g <= 5; g++) {
    const y = padT + (plotH * g) / 5;
    const lossTick = ((maxLoss * (5 - g)) / 5).toFixed(2);
    ctx.textAlign = "left";
    ctx.fillText(lossTick, padL + plotW + 8, y + 4);
  }

  const drawSeries = (series, maxVal, color, dashed) => {
    if (!Array.isArray(series) || series.length === 0) return;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.4;
    if (dashed) ctx.setLineDash([6, 4]);
    ctx.beginPath();
    series.forEach((v, idx) => {
      const x =
        series.length === 1
          ? padL + plotW / 2
          : padL + (idx / (series.length - 1)) * plotW;
      const ratio = Math.max(0, Math.min(1, Number(v) / maxVal));
      const y = padT + plotH - ratio * plotH;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.restore();
  };

  drawSeries(acc, 1.0, "#15803D", false);
  drawSeries(valAcc, 1.0, "#16A34A", true);
  drawSeries(loss, maxLoss, "#D97706", false);
  drawSeries(valLoss, maxLoss, "#DC2626", true);

  // Epoch label
  ctx.fillStyle = "#335240";
  ctx.textAlign = "center";
  ctx.fillText(`Epochs (1 – ${epochs})`, padL + plotW / 2, H - 12);

  // Legend
  const legendItems = [
    { label: "Train Acc", color: "#15803D" },
    { label: "Val Acc", color: "#16A34A" },
    { label: "Train Loss", color: "#D97706" },
    { label: "Val Loss", color: "#DC2626" },
  ];
  let lx = padL;
  legendItems.forEach((item) => {
    ctx.fillStyle = item.color;
    ctx.fillRect(lx, 12, 14, 4);
    ctx.fillStyle = "#0F2418";
    ctx.textAlign = "left";
    ctx.font = "600 11px Segoe UI, sans-serif";
    ctx.fillText(item.label, lx + 18, 17);
    lx += 108;
  });
}

// ---------------------------------------------------------------------------
// Dataset Statistics Tab (Matches 6 Table Headers)
// ---------------------------------------------------------------------------
async function loadDatasetStats() {
  if (state.datasetLoaded) return;
  const tbody = byId("dataset-table-body");
  if (!tbody) return;

  try {
    const data = await apiFetchJson("/dataset-stats");
    state.datasetLoaded = true;

    const totals = data.totals || {};
    const totalEl = byId("ds-total-images");
    const trainEl = byId("ds-train-images");
    const valEl = byId("ds-val-images");
    const testEl = byId("ds-test-images");

    if (totalEl && totals.clean_unique !== undefined) {
      totalEl.textContent = Number(totals.clean_unique).toLocaleString();
    }
    if (trainEl && totals.train !== undefined) {
      trainEl.textContent = Number(totals.train).toLocaleString();
    }
    if (valEl && totals.val !== undefined) {
      valEl.textContent = Number(totals.val).toLocaleString();
    }
    if (testEl && totals.test !== undefined) {
      testEl.textContent = Number(totals.test).toLocaleString();
    }

    const entries = Object.entries(data.per_class || {});
    if (entries.length === 0) {
      tbody.innerHTML = `<tr><td colspan="6" class="muted-note">No dataset split statistics available.</td></tr>`;
      return;
    }

    tbody.innerHTML = entries
      .map(([clsName, row]) => {
        const excluded = Number(row.invalid_excluded || 0) + Number(row.duplicates_removed || 0);
        const splitSummary = `${Number(row.train || 0).toLocaleString()} / ${Number(
          row.val || 0
        ).toLocaleString()} / ${Number(row.test || 0).toLocaleString()}`;
        return `
          <tr>
            <td><strong>${escapeHtml(clsName)}</strong></td>
            <td>${escapeHtml(row.crop)}</td>
            <td>${Number(row.raw_total_files || 0).toLocaleString()}</td>
            <td>${excluded.toLocaleString()}</td>
            <td>${Number(row.clean_unique || 0).toLocaleString()}</td>
            <td>${splitSummary}</td>
          </tr>
        `;
      })
      .join("");
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="6" class="muted-note">${escapeHtml(err.message)}</td></tr>`;
  }
}

// ---------------------------------------------------------------------------
// Initialization
// ---------------------------------------------------------------------------
document.addEventListener("DOMContentLoaded", async () => {
  setupNavigation();
  setupUploadAndCamera();
  setupKnowledgeAndModal();

  await resolveApiBase();
  await Promise.all([checkSystemHealth(), loadClassesCatalog(), loadHeroSnapshot()]);
});
