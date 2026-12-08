/**
 * zones.js
 * Interactive HTML5 canvas editor to draw and persist room zones (Table, Couch, Door...)
 * in normalized [0..1] coordinates.
 */

document.addEventListener("DOMContentLoaded", () => {
  const canvas = document.getElementById("zoneCanvas");
  const ctx = canvas.getContext("2d");
  const hiddenVideo = document.getElementById("zoneHiddenVideo");
  const captureBtn = document.getElementById("captureZoneBgBtn");
  const fileInput = document.getElementById("zoneBgFileInput");

  const zoneForm = document.getElementById("zoneForm");
  const nameInput = document.getElementById("zoneNameInput");
  const typeInput = document.getElementById("zoneTypeInput");
  const colorInput = document.getElementById("zoneColorInput");
  const coordsPreview = document.getElementById("zoneCoordsPreview");
  const saveBtn = document.getElementById("saveZoneBtn");
  const msgEl = document.getElementById("zoneMsg");
  const listEl = document.getElementById("savedZonesList");
  const countEl = document.getElementById("zoneCount");

  let zones = Array.isArray(window.VMA_INITIAL_ZONES) ? window.VMA_INITIAL_ZONES : [];
  let bgImage = null;
  let draftRect = null; // normalized {x1, y1, x2, y2}
  let isDrawing = false;
  let startPt = null;

  const drawCanvas = () => {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (bgImage) {
      ctx.drawImage(bgImage, 0, 0, canvas.width, canvas.height);
    } else {
      ctx.fillStyle = "#0f172a";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.18)";
      for (let x = 80; x < canvas.width; x += 80) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, canvas.height);
        ctx.stroke();
      }
      for (let y = 75; y < canvas.height; y += 75) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(canvas.width, y);
        ctx.stroke();
      }
      ctx.fillStyle = "#94a3b8";
      ctx.font = "14px Segoe UI, sans-serif";
      ctx.fillText("Load a room photo or take a webcam snapshot, then drag to draw zones", 24, 34);
    }

    zones.forEach((z) => {
      const x = z.x1 * canvas.width;
      const y = z.y1 * canvas.height;
      const w = (z.x2 - z.x1) * canvas.width;
      const h = (z.y2 - z.y1) * canvas.height;
      ctx.fillStyle = (z.color || "#38bdf8") + "2b";
      ctx.fillRect(x, y, w, h);
      ctx.strokeStyle = z.color || "#38bdf8";
      ctx.lineWidth = 2;
      ctx.strokeRect(x, y, w, h);
      ctx.fillStyle = z.color || "#38bdf8";
      ctx.font = "bold 14px Segoe UI, sans-serif";
      ctx.fillText(z.zone_name, x + 6, Math.max(18, y + 18));
    });

    if (draftRect) {
      const x = draftRect.x1 * canvas.width;
      const y = draftRect.y1 * canvas.height;
      const w = (draftRect.x2 - draftRect.x1) * canvas.width;
      const h = (draftRect.y2 - draftRect.y1) * canvas.height;
      ctx.setLineDash([6, 4]);
      ctx.strokeStyle = colorInput.value || "#38bdf8";
      ctx.lineWidth = 2;
      ctx.strokeRect(x, y, w, h);
      ctx.setLineDash([]);
    }
  };

  const renderZonesList = () => {
    countEl.textContent = zones.length;
    if (!zones.length) {
      listEl.innerHTML = '<div class="text-muted">No zones configured yet.</div>';
      return;
    }
    listEl.innerHTML = zones
      .map(
        (z) => `
      <div class="list-group-item px-0 d-flex justify-content-between align-items-center">
        <div>
          <span class="d-inline-block rounded-circle me-1" style="width:10px;height:10px;background:${z.color};"></span>
          <strong>${z.zone_name}</strong>
          <div class="text-muted" style="font-size:0.72rem;">
            ${z.zone_type} &bull; (${z.x1.toFixed(2)}, ${z.y1.toFixed(2)}) → (${z.x2.toFixed(2)}, ${z.y2.toFixed(2)})
          </div>
        </div>
        <button type="button" class="btn btn-xs btn-outline-danger py-0 px-2 delete-zone-btn" data-id="${z.id}">&times;</button>
      </div>`
      )
      .join("");

    listEl.querySelectorAll(".delete-zone-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const res = await fetch(`/api/zones/${btn.dataset.id}`, { method: "DELETE" });
        const data = await res.json();
        if (data.ok) {
          zones = data.zones;
          renderZonesList();
          drawCanvas();
        }
      });
    });
  };

  const getNormPoint = (evt) => {
    const rect = canvas.getBoundingClientRect();
    const x = Math.max(0, Math.min(1, (evt.clientX - rect.left) / rect.width));
    const y = Math.max(0, Math.min(1, (evt.clientY - rect.top) / rect.height));
    return { x, y };
  };

  canvas.addEventListener("mousedown", (evt) => {
    isDrawing = true;
    startPt = getNormPoint(evt);
    draftRect = { x1: startPt.x, y1: startPt.y, x2: startPt.x, y2: startPt.y };
  });

  canvas.addEventListener("mousemove", (evt) => {
    if (!isDrawing || !startPt) return;
    const pt = getNormPoint(evt);
    draftRect = {
      x1: Math.min(startPt.x, pt.x),
      y1: Math.min(startPt.y, pt.y),
      x2: Math.max(startPt.x, pt.x),
      y2: Math.max(startPt.y, pt.y),
    };
    drawCanvas();
  });

  window.addEventListener("mouseup", () => {
    if (!isDrawing) return;
    isDrawing = false;
    if (draftRect && (draftRect.x2 - draftRect.x1) > 0.03 && (draftRect.y2 - draftRect.y1) > 0.03) {
      saveBtn.disabled = false;
      coordsPreview.textContent = `Selected box: (${draftRect.x1.toFixed(2)}, ${draftRect.y1.toFixed(2)}) → (${draftRect.x2.toFixed(2)}, ${draftRect.y2.toFixed(2)})`;
    } else {
      draftRect = null;
      saveBtn.disabled = true;
      coordsPreview.textContent = "Drag a larger box on the canvas to select a zone.";
    }
    drawCanvas();
  });

  document.querySelectorAll(".zone-preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      nameInput.value = btn.textContent.trim();
    });
  });

  captureBtn?.addEventListener("click", async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      hiddenVideo.srcObject = stream;
      await hiddenVideo.play();
      setTimeout(() => {
        const tmp = document.createElement("canvas");
        tmp.width = hiddenVideo.videoWidth || 800;
        tmp.height = hiddenVideo.videoHeight || 450;
        tmp.getContext("2d").drawImage(hiddenVideo, 0, 0, tmp.width, tmp.height);
        stream.getTracks().forEach((t) => t.stop());

        const img = new Image();
        img.onload = () => {
          bgImage = img;
          drawCanvas();
        };
        img.src = tmp.toDataURL("image/jpeg", 0.9);
      }, 350);
    } catch (err) {
      msgEl.innerHTML = `<span class="text-danger">Webcam error: ${err.message}</span>`;
    }
  });

  fileInput?.addEventListener("change", () => {
    const file = fileInput.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (e) => {
      const img = new Image();
      img.onload = () => {
        bgImage = img;
        drawCanvas();
      };
      img.src = e.target.result;
    };
    reader.readAsDataURL(file);
  });

  zoneForm?.addEventListener("submit", async (evt) => {
    evt.preventDefault();
    if (!draftRect) return;
    const res = await fetch("/api/zones", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        zone_name: nameInput.value.trim(),
        zone_type: typeInput.value,
        color: colorInput.value,
        ...draftRect,
      }),
    });
    const data = await res.json();
    if (data.ok) {
      zones = data.zones;
      draftRect = null;
      saveBtn.disabled = true;
      nameInput.value = "";
      msgEl.innerHTML = '<span class="text-success">Zone saved!</span>';
      renderZonesList();
      drawCanvas();
    } else {
      msgEl.innerHTML = `<span class="text-danger">${data.error}</span>`;
    }
  });

  renderZonesList();
  drawCanvas();
});
