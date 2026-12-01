(() => {
  const state = {
    samples: [],
    sampleFilter: "all",
    activeSource: null, // { type: 'file', file } | { type: 'sample', relPath }
    lastResult: null,
    loadedImage: null,
    highlightedIdx: -1,
    debounceTimer: null,
    camStream: null,
    camTimer: null,
    camBusy: false,
  };

  const els = {
    deviceBadge: document.getElementById("device-badge"),
    globalAlertPill: document.getElementById("global-alert-pill"),
    errorBanner: document.getElementById("error-banner"),
    checkpointSelect: document.getElementById("checkpoint-select"),
    confSlider: document.getElementById("conf-slider"),
    confValue: document.getElementById("conf-value"),
    nmsSlider: document.getElementById("nms-slider"),
    nmsValue: document.getElementById("nms-value"),
    denoiseSelect: document.getElementById("denoise-select"),
    claheSlider: document.getElementById("clahe-slider"),
    claheValue: document.getElementById("clahe-value"),
    wbToggle: document.getElementById("wb-toggle"),
    sampleGallery: document.getElementById("sample-gallery"),
    dropZone: document.getElementById("drop-zone"),
    fileInput: document.getElementById("file-input"),
    browseBtn: document.getElementById("browse-btn"),
    rerunBtn: document.getElementById("rerun-btn"),
    showBoxesToggle: document.getElementById("show-boxes-toggle"),
    canvas: document.getElementById("detection-canvas"),
    canvasPlaceholder: document.getElementById("canvas-placeholder"),
    loadingOverlay: document.getElementById("loading-overlay"),
    latencyBadge: document.getElementById("latency-badge"),
    predBadge: document.getElementById("pred-badge"),
    probList: document.getElementById("prob-list"),
    statProposals: document.getElementById("stat-proposals"),
    statBoxes: document.getElementById("stat-boxes"),
    statRes: document.getElementById("stat-res"),
    detectionsList: document.getElementById("detections-list"),
    opencvGrid: document.getElementById("opencv-grid"),
    featuresGrid: document.getElementById("features-grid"),
    evalSummaryCards: document.getElementById("eval-summary-cards"),
    evalTableBody: document.querySelector("#eval-table tbody"),
    plotsGrid: document.getElementById("plots-grid"),
    refreshEvalBtn: document.getElementById("refresh-eval-btn"),
    plotModal: document.getElementById("plot-modal"),
    modalTitle: document.getElementById("modal-title"),
    modalImg: document.getElementById("modal-img"),
    modalClose: document.getElementById("modal-close"),
    // Live camera elements
    webcamVideo: document.getElementById("webcam-video"),
    liveCanvas: document.getElementById("live-canvas"),
    livePlaceholder: document.getElementById("live-placeholder"),
    startCamBtn: document.getElementById("start-cam-btn"),
    stopCamBtn: document.getElementById("stop-cam-btn"),
    liveInterval: document.getElementById("live-interval"),
    liveStatusText: document.getElementById("live-status-text"),
    liveLatencyText: document.getElementById("live-latency-text"),
    incidentLog: document.getElementById("incident-log"),
  };

  function showError(msg) {
    if (!msg) {
      els.errorBanner.classList.add("hidden");
      els.errorBanner.textContent = "";
      return;
    }
    els.errorBanner.textContent = msg;
    els.errorBanner.classList.remove("hidden");
  }

  function updateGlobalAlert(alertInfo) {
    if (!alertInfo) return;
    els.globalAlertPill.textContent = alertInfo.level;
    els.globalAlertPill.className = `pill pill-${alertInfo.severity}`;
  }

  function getActiveParams() {
    return {
      checkpoint: els.checkpointSelect.value,
      conf_threshold: parseFloat(els.confSlider.value),
      nms_threshold: parseFloat(els.nmsSlider.value),
      denoise_method: els.denoiseSelect.value,
      clahe_clip_limit: parseFloat(els.claheSlider.value),
      apply_white_balance: els.wbToggle.checked,
    };
  }

  // Tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".tab-btn").forEach((b) => {
        b.classList.toggle("active", b === btn);
        b.setAttribute("aria-selected", String(b === btn));
      });
      document.querySelectorAll(".tab-panel").forEach((panel) => {
        panel.classList.toggle("active", panel.id === `tab-${target}`);
      });
      if (target !== "live" && state.camStream) {
        stopCamera();
      }
    });
  });

  // Load status, checkpoints, evaluation metrics, and plots
  async function loadStatus() {
    try {
      const res = await fetch("/api/status");
      const data = await res.json();
      els.deviceBadge.textContent = `Device: ${String(data.device || "cpu").toUpperCase()}`;

      els.checkpointSelect.innerHTML = "";
      (data.checkpoints || []).forEach((ckpt) => {
        const opt = document.createElement("option");
        opt.value = ckpt;
        opt.textContent = ckpt;
        if (ckpt === "hybrid_best.pt") opt.selected = true;
        els.checkpointSelect.appendChild(opt);
      });

      renderEvaluation(data.evaluation_report, data.plots || []);
    } catch (err) {
      showError(`Failed to load backend status: ${err.message}`);
    }
  }

  function renderEvaluation(report, plots) {
    if (!report || !report.classification_models) {
      els.evalTableBody.innerHTML =
        '<tr><td colspan="8" class="empty-hint">No evaluation report found yet. Run `python3 main.py run-all` first.</td></tr>';
      return;
    }

    const loc = report.localization || {};
    const cards = [
      { label: "Test Samples", value: report.test_samples ?? "--" },
      {
        label: "Best Detector",
        value: report.best_detector_checkpoint
          ? report.best_detector_checkpoint.split("/").pop()
          : "--",
      },
      {
        label: "Localization mAP@0.5",
        value: loc.mAP_50 !== undefined ? loc.mAP_50.toFixed(4) : "--",
      },
      {
        label: "Mean Matched IoU",
        value: loc.mean_matched_iou !== undefined ? loc.mean_matched_iou.toFixed(4) : "--",
      },
    ];
    els.evalSummaryCards.innerHTML = cards
      .map(
        (c) => `
      <div class="stat-box">
        <span class="stat-label">${c.label}</span>
        <strong>${c.value}</strong>
      </div>`
      )
      .join("");

    const rows = Object.entries(report.classification_models).map(([name, m]) => {
      return `
        <tr>
          <td><strong>${name.toUpperCase()}</strong></td>
          <td>${m.accuracy.toFixed(4)}</td>
          <td>${m.precision_macro.toFixed(4)}</td>
          <td>${m.recall_macro.toFixed(4)}</td>
          <td>${m.f1_macro.toFixed(4)}</td>
          <td>${m.roc_auc_macro.toFixed(4)}</td>
          <td>${m.latency_ms_per_image.toFixed(2)}</td>
          <td>${m.fps.toFixed(1)}</td>
        </tr>`;
    });
    els.evalTableBody.innerHTML = rows.join("");

    if (!plots.length) {
      els.plotsGrid.innerHTML = '<div class="empty-hint">No evaluation plots found.</div>';
      return;
    }
    els.plotsGrid.innerHTML = plots
      .map((name) => {
        const niceTitle = name.replace(".png", "").replaceAll("_", " ").toUpperCase();
        const url = `/api/plot/${encodeURIComponent(name)}`;
        return `
          <div class="plot-card" data-url="${url}" data-title="${niceTitle}">
            <img src="${url}" alt="${niceTitle}" loading="lazy" />
            <div class="plot-caption">${niceTitle}</div>
          </div>`;
      })
      .join("");

    els.plotsGrid.querySelectorAll(".plot-card").forEach((card) => {
      card.addEventListener("click", () => {
        els.modalTitle.textContent = card.dataset.title;
        els.modalImg.src = card.dataset.url;
        els.plotModal.classList.remove("hidden");
      });
    });
  }

  els.modalClose.addEventListener("click", () => els.plotModal.classList.add("hidden"));
  els.plotModal.querySelector(".modal-backdrop").addEventListener("click", () => {
    els.plotModal.classList.add("hidden");
  });
  els.refreshEvalBtn.addEventListener("click", loadStatus);

  // Sample Gallery
  async function loadSamples() {
    try {
      const res = await fetch("/api/samples");
      const data = await res.json();
      state.samples = data.samples || [];
      renderSamples();
      // Auto-load first fire sample on startup for immediate showcase
      const firstFire = state.samples.find((s) => s.class === "fire") || state.samples[0];
      if (firstFire && els.checkpointSelect.options.length > 0) {
        selectSample(firstFire.rel_path);
      }
    } catch (err) {
      els.sampleGallery.innerHTML = `<div class="empty-hint">Unable to load samples: ${err.message}</div>`;
    }
  }

  function renderSamples() {
    const filtered =
      state.sampleFilter === "all"
        ? state.samples
        : state.samples.filter((s) => s.class === state.sampleFilter);

    if (!filtered.length) {
      els.sampleGallery.innerHTML = '<div class="empty-hint">No sample images available.</div>';
      return;
    }

    els.sampleGallery.innerHTML = filtered
      .map((s) => {
        const activeCls =
          state.activeSource?.type === "sample" && state.activeSource.relPath === s.rel_path
            ? "active"
            : "";
        return `
          <div class="sample-item ${activeCls}" data-rel="${s.rel_path}" title="${s.rel_path}">
            <img src="${s.url}" alt="${s.filename}" loading="lazy" />
            <span class="sample-tag ${s.class}">${s.class}</span>
          </div>`;
      })
      .join("");

    els.sampleGallery.querySelectorAll(".sample-item").forEach((item) => {
      item.addEventListener("click", () => selectSample(item.dataset.rel));
    });
  }

  document.querySelectorAll(".filter-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      state.sampleFilter = chip.dataset.filter;
      document.querySelectorAll(".filter-chip").forEach((c) => c.classList.toggle("active", c === chip));
      renderSamples();
    });
  });

  function selectSample(relPath) {
    state.activeSource = { type: "sample", relPath };
    els.rerunBtn.disabled = false;
    renderSamples();
    runDetection();
  }

  // Upload & Drag-Drop
  els.browseBtn.addEventListener("click", () => els.fileInput.click());
  els.fileInput.addEventListener("change", () => {
    if (els.fileInput.files && els.fileInput.files[0]) {
      state.activeSource = { type: "file", file: els.fileInput.files[0] };
      els.rerunBtn.disabled = false;
      renderSamples();
      runDetection();
    }
  });

  ["dragenter", "dragover"].forEach((evt) => {
    els.dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      els.dropZone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((evt) => {
    els.dropZone.addEventListener(evt, (e) => {
      e.preventDefault();
      els.dropZone.classList.remove("dragover");
    });
  });
  els.dropZone.addEventListener("drop", (e) => {
    const file = e.dataTransfer?.files?.[0];
    if (file && file.type.startsWith("image/")) {
      state.activeSource = { type: "file", file };
      els.rerunBtn.disabled = false;
      renderSamples();
      runDetection();
    }
  });

  // Live Parameter Sliders & Re-run
  function scheduleRerun() {
    if (!state.activeSource) return;
    clearTimeout(state.debounceTimer);
    state.debounceTimer = setTimeout(runDetection, 180);
  }

  els.confSlider.addEventListener("input", () => {
    els.confValue.textContent = parseFloat(els.confSlider.value).toFixed(2);
    scheduleRerun();
  });
  els.nmsSlider.addEventListener("input", () => {
    els.nmsValue.textContent = parseFloat(els.nmsSlider.value).toFixed(2);
    scheduleRerun();
  });
  els.claheSlider.addEventListener("input", () => {
    els.claheValue.textContent = parseFloat(els.claheSlider.value).toFixed(1);
    scheduleRerun();
  });
  [els.checkpointSelect, els.denoiseSelect, els.wbToggle].forEach((el) => {
    el.addEventListener("change", scheduleRerun);
  });
  els.rerunBtn.addEventListener("click", runDetection);
  els.showBoxesToggle.addEventListener("change", drawCanvas);

  async function runDetection() {
    if (!state.activeSource) return;
    showError(null);
    els.loadingOverlay.classList.remove("hidden");

    try {
      const formData = new FormData();
      const params = getActiveParams();
      Object.entries(params).forEach(([k, v]) => formData.append(k, String(v)));

      if (state.activeSource.type === "file") {
        formData.append("file", state.activeSource.file);
      } else {
        formData.append("sample_rel", state.activeSource.relPath);
      }

      const res = await fetch("/api/detect", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || `HTTP ${res.status}`);
      }
      state.lastResult = data;
      state.highlightedIdx = -1;
      await renderDetectionResult(data);
    } catch (err) {
      showError(err.message);
    } finally {
      els.loadingOverlay.classList.add("hidden");
    }
  }

  function loadImageObj(src) {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = reject;
      img.src = src;
    });
  }

  async function renderDetectionResult(data) {
    els.canvasPlaceholder.classList.add("hidden");
    els.latencyBadge.textContent = `${data.inference_ms.toFixed(1)} ms`;
    updateGlobalAlert(data.alert);

    els.predBadge.textContent = data.predicted_label.toUpperCase();
    els.predBadge.className = `status-tag status-${data.predicted_label}`;

    // Probabilities
    Object.entries(data.probabilities).forEach(([cls, prob]) => {
      const row = els.probList.querySelector(`.prob-row[data-cls="${cls}"]`);
      if (!row) return;
      const pct = (prob * 100).toFixed(1);
      row.querySelector(".prob-pct").textContent = `${pct}%`;
      row.querySelector(".prob-fill").style.width = `${pct}%`;
    });

    els.statProposals.textContent = String(data.proposals_count ?? 0);
    els.statBoxes.textContent = String((data.detections || []).length);
    els.statRes.textContent = `${data.image_size.width}×${data.image_size.height}`;

    // Detections list
    const dets = data.detections || [];
    if (!dets.length) {
      els.detectionsList.innerHTML = '<div class="empty-hint">No localized boxes above threshold.</div>';
    } else {
      els.detectionsList.innerHTML = dets
        .map(
          (d, idx) => `
          <div class="det-row" data-idx="${idx}">
            <span><strong style="color:${d.label === "fire" ? "#ff5722" : "#f59e0b"}">${d.label.toUpperCase()}</strong> [${d.x1}, ${d.y1}, ${d.x2}, ${d.y2}]</span>
            <span class="mono-val">${(d.confidence * 100).toFixed(1)}% (${d.source})</span>
          </div>`
        )
        .join("");

      els.detectionsList.querySelectorAll(".det-row").forEach((row) => {
        row.addEventListener("mouseenter", () => {
          state.highlightedIdx = Number(row.dataset.idx);
          drawCanvas();
        });
        row.addEventListener("mouseleave", () => {
          state.highlightedIdx = -1;
          drawCanvas();
        });
      });
    }

    // OpenCV 6-panel preprocessing
    const panels = data.preprocessing_panels || [];
    els.opencvGrid.innerHTML = panels
      .map(
        (p) => `
        <figure class="opencv-tile" style="margin:0">
          <img src="${p.image}" alt="${p.title}" />
          <figcaption>${p.title}</figcaption>
        </figure>`
      )
      .join("");

    // Handcrafted features
    const feats = data.key_features || [];
    els.featuresGrid.innerHTML = feats
      .map(
        (f) => `
        <div class="feat-item">
          <span class="feat-name">${f.name}</span>
          <span class="feat-val">${f.value}</span>
        </div>`
      )
      .join("");

    // Draw image + boxes on interactive canvas
    state.loadedImage = await loadImageObj(data.original_image);
    drawCanvas();
  }

  function drawOverlayBoxes(ctx, detections, width, height, highlightIdx = -1) {
    detections.forEach((d, idx) => {
      const isFire = d.label === "fire";
      const color = isFire ? "#ff5722" : "#f59e0b";
      const isHl = idx === highlightIdx;

      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = isHl ? 4 : Math.max(2, Math.round(width / 160));
      if (isHl) {
        ctx.fillStyle = isFire ? "rgba(255, 87, 34, 0.22)" : "rgba(245, 158, 11, 0.22)";
        ctx.fillRect(d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1);
      }
      ctx.strokeRect(d.x1, d.y1, d.x2 - d.x1, d.y2 - d.y1);

      const label = `${d.label.toUpperCase()} ${(d.confidence * 100).toFixed(0)}%`;
      const fontSize = Math.max(12, Math.round(height / 24));
      ctx.font = `700 ${fontSize}px -apple-system, sans-serif`;
      const textW = ctx.measureText(label).width + 10;
      const boxH = fontSize + 8;
      const labelY = Math.max(0, d.y1 - boxH);

      ctx.fillStyle = color;
      ctx.fillRect(d.x1, labelY, textW, boxH);
      ctx.fillStyle = "#ffffff";
      ctx.fillText(label, d.x1 + 5, labelY + fontSize + 1);
      ctx.restore();
    });
  }

  function drawCanvas() {
    if (!state.loadedImage || !state.lastResult) return;
    const img = state.loadedImage;
    const canvas = els.canvas;
    canvas.width = img.naturalWidth;
    canvas.height = img.naturalHeight;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0);

    if (els.showBoxesToggle.checked) {
      drawOverlayBoxes(
        ctx,
        state.lastResult.detections || [],
        canvas.width,
        canvas.height,
        state.highlightedIdx
      );
    }
  }

  // Live Camera Streaming
  async function startCamera() {
    showError(null);
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showError("Webcam API is unavailable in this browser context.");
      return;
    }
    try {
      state.camStream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      els.webcamVideo.srcObject = state.camStream;
      await els.webcamVideo.play();
      els.livePlaceholder.classList.add("hidden");
      els.startCamBtn.disabled = true;
      els.stopCamBtn.disabled = false;
      els.liveStatusText.textContent = "STREAMING";

      const intervalMs = Math.max(150, parseInt(els.liveInterval.value || "350", 10));
      state.camTimer = setInterval(captureAndDetectFrame, intervalMs);
    } catch (err) {
      showError(`Unable to access webcam: ${err.message}`);
    }
  }

  function stopCamera() {
    if (state.camTimer) {
      clearInterval(state.camTimer);
      state.camTimer = null;
    }
    if (state.camStream) {
      state.camStream.getTracks().forEach((t) => t.stop());
      state.camStream = null;
    }
    els.startCamBtn.disabled = false;
    els.stopCamBtn.disabled = true;
    els.liveStatusText.textContent = "STOPPED";
  }

  async function captureAndDetectFrame() {
    if (state.camBusy || !state.camStream) return;
    const video = els.webcamVideo;
    if (!video.videoWidth || !video.videoHeight) return;

    state.camBusy = true;
    try {
      const canvas = els.liveCanvas;
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

      const dataUrl = canvas.toDataURL("image/jpeg", 0.8);
      const t0 = performance.now();
      const res = await fetch("/api/detect-frame", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: dataUrl, ...getActiveParams() }),
      });
      const data = await res.json();
      if (!res.ok) return;

      const rtt = performance.now() - t0;
      drawOverlayBoxes(ctx, data.detections || [], canvas.width, canvas.height);
      els.liveStatusText.textContent = `${data.alert.level} (${(
        data.probabilities[data.predicted_label] * 100
      ).toFixed(1)}%)`;
      els.liveLatencyText.textContent = `${data.inference_ms.toFixed(1)} ms (RTT ${rtt.toFixed(0)} ms)`;
      updateGlobalAlert(data.alert);

      if (data.predicted_label !== "normal") {
        const ts = new Date().toLocaleTimeString();
        const item = document.createElement("li");
        item.textContent = `[${ts}] ${data.alert.level} — ${data.detections.length} box(es)`;
        if (els.incidentLog.querySelector(".empty-hint")) {
          els.incidentLog.innerHTML = "";
        }
        els.incidentLog.prepend(item);
        while (els.incidentLog.children.length > 25) {
          els.incidentLog.removeChild(els.incidentLog.lastChild);
        }
      }
    } finally {
      state.camBusy = false;
    }
  }

  els.startCamBtn.addEventListener("click", startCamera);
  els.stopCamBtn.addEventListener("click", stopCamera);

  // Initialize app
  loadStatus().then(loadSamples);
})();
