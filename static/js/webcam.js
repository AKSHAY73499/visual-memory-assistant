/**
 * webcam.js
 * Handles drag-and-drop image upload previews and browser webcam capture.
 */

document.addEventListener("DOMContentLoaded", () => {
  const fileInput = document.getElementById("imageFileInput");
  const dropzone = document.getElementById("uploadDropzone");
  const uploadPreview = document.getElementById("uploadPreviewImg");
  const uploadPlaceholder = document.getElementById("uploadPlaceholder");
  const uploadForm = document.getElementById("fileUploadForm");
  const uploadSubmitBtn = document.getElementById("uploadSubmitBtn");

  const showFilePreview = (file) => {
    if (!file || !file.type.startsWith("image/")) return;
    const reader = new FileReader();
    reader.onload = (e) => {
      if (uploadPreview && uploadPlaceholder) {
        uploadPreview.src = e.target.result;
        uploadPreview.classList.remove("d-none");
        uploadPlaceholder.classList.add("d-none");
      }
    };
    reader.readAsDataURL(file);
  };

  if (dropzone && fileInput) {
    dropzone.addEventListener("click", () => fileInput.click());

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
      if (e.dataTransfer.files.length) {
        fileInput.files = e.dataTransfer.files;
        showFilePreview(e.dataTransfer.files[0]);
      }
    });

    fileInput.addEventListener("change", () => {
      if (fileInput.files.length) {
        showFilePreview(fileInput.files[0]);
      }
    });
  }

  if (uploadForm && uploadSubmitBtn) {
    uploadForm.addEventListener("submit", () => {
      uploadSubmitBtn.disabled = true;
      uploadSubmitBtn.innerHTML =
        '<span class="spinner-border spinner-border-sm me-2"></span>Analyzing with YOLO...';
    });
  }

  // Webcam Capture Controls
  const startCamBtn = document.getElementById("startWebcamBtn");
  const stopCamBtn = document.getElementById("stopWebcamBtn");
  const captureBtn = document.getElementById("capturePhotoBtn");
  const retakeBtn = document.getElementById("retakePhotoBtn");
  const saveCamBtn = document.getElementById("saveWebcamBtn");
  const videoEl = document.getElementById("webcamVideo");
  const canvasEl = document.getElementById("webcamCanvas");
  const capturedImgEl = document.getElementById("webcamCapturedImg");
  const webcamPlaceholder = document.getElementById("webcamPlaceholder");
  const webcamDataInput = document.getElementById("webcamImageData");
  const webcamForm = document.getElementById("webcamUploadForm");
  const webcamStatus = document.getElementById("webcamStatus");

  let mediaStream = null;

  const stopStream = () => {
    if (mediaStream) {
      mediaStream.getTracks().forEach((track) => track.stop());
      mediaStream = null;
    }
    if (videoEl) {
      videoEl.srcObject = null;
      videoEl.classList.add("d-none");
    }
  };

  if (startCamBtn && videoEl) {
    startCamBtn.addEventListener("click", async () => {
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        if (webcamStatus) {
          webcamStatus.textContent = "Webcam API is not supported in this browser.";
          webcamStatus.classList.remove("d-none");
        }
        return;
      }

      try {
        mediaStream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "environment", width: { ideal: 1280 }, height: { ideal: 720 } },
          audio: false,
        });
        videoEl.srcObject = mediaStream;
        videoEl.classList.remove("d-none");
        capturedImgEl?.classList.add("d-none");
        webcamPlaceholder?.classList.add("d-none");
        webcamStatus?.classList.add("d-none");

        captureBtn.disabled = false;
        stopCamBtn.disabled = false;
        startCamBtn.disabled = true;
        retakeBtn.classList.add("d-none");
        saveCamBtn.disabled = true;
      } catch (err) {
        if (webcamStatus) {
          webcamStatus.textContent = `Unable to access camera: ${err.message}`;
          webcamStatus.classList.remove("d-none");
        }
      }
    });
  }

  if (stopCamBtn) {
    stopCamBtn.addEventListener("click", () => {
      stopStream();
      webcamPlaceholder?.classList.remove("d-none");
      startCamBtn.disabled = false;
      captureBtn.disabled = true;
      stopCamBtn.disabled = true;
    });
  }

  if (captureBtn && videoEl && canvasEl && capturedImgEl) {
    captureBtn.addEventListener("click", () => {
      if (!mediaStream) return;
      canvasEl.width = videoEl.videoWidth || 640;
      canvasEl.height = videoEl.videoHeight || 480;
      const ctx = canvasEl.getContext("2d");
      ctx.drawImage(videoEl, 0, 0, canvasEl.width, canvasEl.height);

      const dataUrl = canvasEl.toDataURL("image/jpeg", 0.92);
      webcamDataInput.value = dataUrl;
      capturedImgEl.src = dataUrl;
      capturedImgEl.classList.remove("d-none");
      videoEl.classList.add("d-none");

      stopStream();
      startCamBtn.disabled = false;
      captureBtn.disabled = true;
      stopCamBtn.disabled = true;
      retakeBtn.classList.remove("d-none");
      saveCamBtn.disabled = false;
    });
  }

  if (retakeBtn && startCamBtn) {
    retakeBtn.addEventListener("click", () => {
      webcamDataInput.value = "";
      capturedImgEl?.classList.add("d-none");
      saveCamBtn.disabled = true;
      retakeBtn.classList.add("d-none");
      startCamBtn.click();
    });
  }

  if (webcamForm && saveCamBtn) {
    webcamForm.addEventListener("submit", () => {
      saveCamBtn.disabled = true;
      saveCamBtn.innerHTML =
        '<span class="spinner-border spinner-border-sm me-2"></span>Detecting Objects...';
    });
  }
});
