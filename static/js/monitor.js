/**
 * monitor.js
 * Smooth 30 FPS browser video + lightweight canvas AI overlay (zero video lag),
 * plus Local OpenCV Camera mode fallback and live telemetry rendering.
 */

document.addEventListener("DOMContentLoaded", () => {
  const startBtn = document.getElementById("startMonitorBtn");
  const stopBtn = document.getElementById("stopMonitorBtn");
  const deepScanBtn = document.getElementById("deepScanBtn");
  const modeSelect = document.getElementById("monitorModeSelect");
  const consentCheckbox = document.getElementById("consentCheckbox");
  const blurCheckbox = document.getElementById("blurFacesCheckbox");
  const statusBadge = document.getElementById("monitorStatusBadge");
  const errorAlert = document.getElementById("monitorErrorAlert");
  const cpuBadge = document.getElementById("cpuStatsBadge");

  const videoEl = document.getElementById("monitorVideo");
  const overlayCanvas = document.getElementById("monitorOverlayCanvas");
  const captureCanvas = document.getElementById("monitorCaptureCanvas");
  const annotatedImg = document.getElementById("annotatedLiveImg");
  const placeholderEl = document.getElementById("monitorPlaceholder");

  const peopleListEl = document.getElementById("livePeopleList");
  const objectsListEl = document.getElementById("liveObjectsList");
  const eventsListEl = document.getElementById("liveEventsList");

  let stream = null;
  let timerId = null;
  let inFlight = false;
  let forceHighRecallNext = false;
  let isActive = Boolean(window.VMA_MONITOR_INIT_ACTIVE);

  const intervalMs = Math.max(600, Number(window.VMA_MONITOR_INTERVAL_MS || 900));

  const POSE_LINKS = [
    [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
    [5, 11], [6, 12], [11, 12], [11, 13], [13, 15], [12, 14], [14, 16],
  ];

  const showError = (msg) => {
    if (!errorAlert) return;
    if (!msg) {
      errorAlert.classList.add("d-none");
      errorAlert.textContent = "";
    } else {
      errorAlert.textContent = msg;
      errorAlert.classList.remove("d-none");
    }
  };

  const setRunningUI = (active) => {
    isActive = active;
    startBtn.disabled = active;
    stopBtn.disabled = !active;
    deepScanBtn.disabled = !active;
    modeSelect.disabled = active;

    if (active) {
      statusBadge.className = "badge bg-danger px-3 py-2";
      statusBadge.innerHTML = '<span class="pulse-dot me-1"></span> MONITORING LIVE';
    } else {
      statusBadge.className = "badge bg-secondary px-3 py-2";
      statusBadge.textContent = "IDLE / STOPPED";
    }
  };

  const drawLiveOverlay = (state) => {
    if (!overlayCanvas || !videoEl || modeSelect.value !== "browser" || !videoEl.videoWidth) return;
    const rect = videoEl.getBoundingClientRect();
    if (!rect.width || !rect.height) return;

    overlayCanvas.width = rect.width;
    overlayCanvas.height = rect.height;
    const ctx = overlayCanvas.getContext("2d");
    ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);

    const fw = Math.max(1, state.frame_width || 640);
    const fh = Math.max(1, state.frame_height || 480);
    const sx = overlayCanvas.width / fw;
    const sy = overlayCanvas.height / fh;

    // 1. Draw configured room zones
    (state.zones || []).forEach((z) => {
      const zx = z.x1 * overlayCanvas.width;
      const zy = z.y1 * overlayCanvas.height;
      const zw = (z.x2 - z.x1) * overlayCanvas.width;
      const zh = (z.y2 - z.y1) * overlayCanvas.height;
      ctx.fillStyle = (z.color || "#38bdf8") + "20";
      ctx.fillRect(zx, zy, zw, zh);
      ctx.strokeStyle = z.color || "#38bdf8";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(zx, zy, zw, zh);
      ctx.fillStyle = z.color || "#38bdf8";
      ctx.font = "bold 12px Segoe UI, sans-serif";
      ctx.fillText(z.zone_name, zx + 5, Math.max(14, zy + 15));
    });

    // 2. Draw tracked objects
    (state.objects || []).forEach((obj) => {
      if (obj.status === "missing" || !obj.bbox) return;
      const [x1, y1, x2, y2] = obj.bbox;
      const bx = x1 * sx;
      const by = y1 * sy;
      const bw = (x2 - x1) * sx;
      const bh = (y2 - y1) * sy;

      const color = obj.status === "active" ? "#38bdf8" : "#fbbf24";
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.strokeRect(bx, by, bw, bh);

      const label = `${obj.object_name} (${obj.zone}) ${Math.round(obj.confidence * 100)}%`;
      ctx.font = "bold 12px Segoe UI, sans-serif";
      const tw = ctx.measureText(label).width;
      const ly = Math.max(18, by);
      ctx.fillStyle = color;
      ctx.fillRect(bx, ly - 18, tw + 10, 18);
      ctx.fillStyle = "#0f172a";
      ctx.fillText(label, bx + 5, ly - 5);
    });

    // 3. Draw anonymous person tracks & pose skeletons
    (state.people || []).forEach((p) => {
      if (!p.bbox) return;
      const [x1, y1, x2, y2] = p.bbox;
      const bx = x1 * sx;
      const by = y1 * sy;
      const bw = (x2 - x1) * sx;
      const bh = (y2 - y1) * sy;

      ctx.strokeStyle = "#10b981";
      ctx.lineWidth = 2;
      ctx.strokeRect(bx, by, bw, bh);
      ctx.fillStyle = "#10b981";
      ctx.font = "bold 12px Segoe UI, sans-serif";
      ctx.fillText(`${p.track_id} (${p.zone})`, bx + 4, Math.max(14, by - 5));

      const kps = p.keypoints || [];
      ctx.strokeStyle = "#34d399";
      ctx.lineWidth = 2;
      POSE_LINKS.forEach(([a, b]) => {
        if (kps[a] && kps[b] && kps[a][2] > 0.35 && kps[b][2] > 0.35) {
          ctx.beginPath();
          ctx.moveTo(kps[a][0] * sx, kps[a][1] * sy);
          ctx.lineTo(kps[b][0] * sx, kps[b][1] * sy);
          ctx.stroke();
        }
      });
    });
  };

  const renderState = (state) => {
    if (!state) return;
    if (state.last_error) {
      showError(state.last_error);
    }

    if (cpuBadge) {
      const tag = state.skipped_idle ? " | Idle Skipped" : state.high_recall_pass ? " | Deep Scan" : "";
      cpuBadge.textContent = `Processed: ${state.frames_processed} | Idle Skipped: ${state.frames_skipped_idle}${tag}`;
    }

    if (modeSelect.value === "browser") {
      drawLiveOverlay(state);
    } else if (state.annotated_frame && annotatedImg) {
      annotatedImg.src = state.annotated_frame;
      annotatedImg.classList.remove("d-none");
      placeholderEl?.classList.add("d-none");
    }

    if (peopleListEl) {
      if (state.people && state.people.length) {
        peopleListEl.innerHTML = state.people
          .map(
            (p) => `
            <div class="d-flex justify-content-between align-items-center py-1 border-bottom">
              <span><strong class="text-success">${p.track_id}</strong> &bull; ${p.zone}</span>
              <span class="badge bg-success bg-opacity-10 text-success">${Math.round(p.confidence * 100)}%</span>
            </div>`
          )
          .join("");
      } else {
        peopleListEl.textContent = "No active people detected.";
      }
    }

    if (objectsListEl) {
      if (state.objects && state.objects.length) {
        objectsListEl.innerHTML = state.objects
          .map((o) => {
            const badgeCls =
              o.status === "active" ? "bg-primary" : o.status === "occluded" ? "bg-warning text-dark" : "bg-secondary";
            return `
            <div class="d-flex justify-content-between align-items-center py-1 border-bottom">
              <div>
                <strong class="text-capitalize">${o.object_name}</strong>
                <span class="text-muted">(${o.track_id})</span>
                <div style="font-size: 0.74rem;" class="text-muted">Zone: ${o.zone} &bull; ${o.last_seen}</div>
              </div>
              <span class="badge ${badgeCls}">${o.status}</span>
            </div>`;
          })
          .join("");
      } else {
        objectsListEl.textContent = "No objects tracked yet.";
      }
    }

    if (eventsListEl && state.recent_events) {
      if (state.recent_events.length) {
        eventsListEl.innerHTML = state.recent_events
          .map((ev) => {
            const desc =
              ev.category === "person"
                ? `${ev.actor} ${ev.event_type.replace("_", " ")} ${ev.object_name || ""} @ ${ev.location || "room"}`
                : `${ev.object_name} ${ev.event_type} ${ev.previous_location ? `${ev.previous_location} → ` : ""}${ev.current_location}`;
            return `
            <div class="py-1 border-bottom">
              <div class="fw-semibold">${desc}</div>
              <div class="text-muted" style="font-size: 0.72rem;">${ev.timestamp}</div>
            </div>`;
          })
          .join("");
      } else {
        eventsListEl.textContent = "No confirmed events in this session yet.";
      }
    }
  };

  const stopCameraAndTimer = () => {
    if (timerId) {
      clearInterval(timerId);
      timerId = null;
    }
    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }
    if (videoEl) {
      videoEl.srcObject = null;
      videoEl.classList.add("d-none");
    }
    if (overlayCanvas) {
      overlayCanvas.getContext("2d").clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
      overlayCanvas.classList.add("d-none");
    }
  };

  const sendBrowserFrame = async () => {
    if (!isActive || inFlight || !stream || !videoEl.videoWidth) return;
    inFlight = true;
    try {
      // Keep uploaded frame at 640px wide for fast inference and low latency
      captureCanvas.width = Math.min(640, videoEl.videoWidth);
      captureCanvas.height = Math.round((captureCanvas.width / videoEl.videoWidth) * videoEl.videoHeight);
      const ctx = captureCanvas.getContext("2d");
      ctx.drawImage(videoEl, 0, 0, captureCanvas.width, captureCanvas.height);
      const dataUrl = captureCanvas.toDataURL("image/jpeg", 0.78);

      const res = await fetch("/api/monitor/frame", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          frame: dataUrl,
          force_high_recall: forceHighRecallNext,
        }),
      });
      forceHighRecallNext = false;
      const data = await res.json();
      if (!res.ok || !data.ok) {
        showError(data.error || "Frame processing failed.");
      } else {
        showError("");
        renderState(data.state);
      }
    } catch (err) {
      showError(`Connection interrupted: ${err.message}`);
    } finally {
      inFlight = false;
    }
  };

  const pollServerCamera = async () => {
    if (!isActive || inFlight) return;
    inFlight = true;
    try {
      const res = await fetch("/api/monitor/state");
      const data = await res.json();
      if (data.ok) {
        renderState(data.state);
        if (!data.state.active) {
          setRunningUI(false);
          stopCameraAndTimer();
        }
      }
    } catch (err) {
      showError(`Status poll failed: ${err.message}`);
    } finally {
      inFlight = false;
    }
  };

  const savePrivacy = async () => {
    await fetch("/api/monitor/consent", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        monitoring_consent: consentCheckbox.checked,
        blur_faces: blurCheckbox.checked,
      }),
    });
  };
  consentCheckbox?.addEventListener("change", savePrivacy);
  blurCheckbox?.addEventListener("change", savePrivacy);

  startBtn?.addEventListener("click", async () => {
    showError("");
    if (!consentCheckbox.checked) {
      showError("Please confirm the privacy consent toggle before starting room monitoring.");
      return;
    }

    const mode = modeSelect.value;
    if (mode === "browser") {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        showError("Browser webcam API is unavailable here. Try Local OpenCV Camera mode or open on http://127.0.0.1:5000.");
        return;
      }
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 960 }, height: { ideal: 540 } },
          audio: false,
        });
        videoEl.srcObject = stream;
        await videoEl.play();
        videoEl.classList.remove("d-none");
        overlayCanvas.classList.remove("d-none");
        annotatedImg?.classList.add("d-none");
        placeholderEl?.classList.add("d-none");
      } catch (err) {
        showError(`Camera access failed: ${err.message}`);
        return;
      }
    }

    const res = await fetch("/api/monitor/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        mode,
        consent_accepted: consentCheckbox.checked,
      }),
    });
    const data = await res.json();
    if (!res.ok || !data.ok) {
      stopCameraAndTimer();
      showError(data.error || "Failed to start monitoring.");
      return;
    }

    setRunningUI(true);
    renderState(data.state);

    if (mode === "browser") {
      forceHighRecallNext = true;
      setTimeout(sendBrowserFrame, 200);
      timerId = setInterval(sendBrowserFrame, intervalMs);
    } else {
      timerId = setInterval(pollServerCamera, intervalMs);
    }
  });

  stopBtn?.addEventListener("click", async () => {
    stopCameraAndTimer();
    placeholderEl?.classList.remove("d-none");
    setRunningUI(false);
    const res = await fetch("/api/monitor/stop", { method: "POST" });
    const data = await res.json();
    if (data.ok) renderState(data.state);
  });

  deepScanBtn?.addEventListener("click", () => {
    forceHighRecallNext = true;
    sendBrowserFrame();
  });

  if (isActive && window.VMA_MONITOR_INIT_MODE === "server_camera") {
    timerId = setInterval(pollServerCamera, intervalMs);
  }
});
