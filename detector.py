"""
detector.py
Image validation, preprocessing (Pillow & OpenCV), multi-model YOLO + CLIP crop
verification, single-object search highlighting, and YOLO-Pose detection.
"""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path
from typing import Any
import uuid

import cv2
from PIL import Image, ImageOps, UnidentifiedImageError
import torch

from config import Config

# Keep Ultralytics settings inside the project workspace so restricted environments work cleanly
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parent / ".ultralytics"))
from ultralytics import YOLO, YOLOWorld  # noqa: E402

try:
    import clip as openai_clip
except ImportError:
    openai_clip = None

_coco_model: YOLO | None = None
_oiv7_model: YOLO | None = None
_world_model: YOLOWorld | None = None
_pose_model: YOLO | None = None
_world_unavailable = False

_clip_model: Any = None
_clip_preprocess: Any = None
_clip_text_features: torch.Tensor | None = None

# Curated everyday personal items for YOLO-World open-vocabulary detection
# Note: keep base nouns clear and avoid look-alike clutter where possible
WORLD_DEFAULT_CLASSES = [
    "clock",
    "glasses",
    "camera",
    "cup",
    "bottle",
    "water bottle",
    "book",
    "notebook",
    "sticky note",
    "pencil",
    "pen",
    "eraser",
    "keys",
    "keychain",
    "wallet",
    "mobile phone",
    "laptop",
    "tablet",
    "headphones",
    "earbuds",
    "watch",
    "mouse",
    "keyboard",
    "backpack",
    "handbag",
    "charger",
    "cable",
    "remote",
    "umbrella",
    "chair",
    "bag",
]

# Fine-grained zero-shot CLIP labels for refining ambiguous bounding-box crops
CLIP_REFINEMENT_LABELS = [
    "notebook",
    "sticky note",
    "book",
    "mobile phone",
    "camera",
    "eyeglasses",
    "scissors",
    "pencil",
    "pen",
    "alarm clock",
    "coffee cup",
    "water bottle",
    "keys",
    "wallet",
    "remote control",
    "laptop",
    "computer mouse",
    "keyboard",
    "headphones",
    "watch",
    "eraser",
    "backpack",
    "handbag",
]

CLIP_TO_CANONICAL = {
    "eyeglasses": "glasses",
    "alarm clock": "alarm clock",
    "coffee cup": "cup",
    "remote control": "remote",
    "computer mouse": "mouse",
}

# Only refine detections whose raw label falls into ambiguous look-alike visual families
AMBIGUOUS_LABELS = {
    "book",
    "mobile phone",
    "cell phone",
    "scissors",
    "remote",
    "watch",
}

# Distinct BGR palette for bounding boxes
BOX_PALETTE = [
    (56, 189, 248),   # Sky blue
    (52, 211, 153),   # Emerald
    (251, 191, 36),   # Amber
    (244, 114, 182),  # Pink
    (167, 139, 250),  # Violet
    (248, 113, 113),  # Coral
]

# Fine-grained classes that override common generic/look-alike misclassifications
PRIORITY_OVERRIDES: dict[str, set[str]] = {
    "glasses": {"scissors"},
    "sunglasses": {"scissors"},
    "pencil": {"scissors", "toothbrush", "knife"},
    "pen": {"scissors", "toothbrush", "knife"},
    "camera": {"cell phone", "mobile phone"},
    "alarm clock": {"watch", "wall clock"},
    "clock": {"watch", "wall clock"},
    "notebook": {"mobile phone", "cell phone"},
    "sticky note": {"mobile phone", "cell phone", "book"},
}

SYNONYMOUS_GROUPS = [
    {"clock", "alarm clock", "wall clock", "digital clock", "watch"},
    {"cup", "coffee cup", "mug", "tea", "measuring cup"},
    {"cell phone", "mobile phone", "telephone"},
    {"glasses", "sunglasses"},
    {"book", "notebook", "sticky note"},
    {"bottle", "water bottle"},
    {"pen", "pencil"},
]


def get_yolo_model() -> YOLO:
    """Lazy-load and cache the primary COCO YOLO model."""
    global _coco_model
    if _coco_model is None:
        _coco_model = YOLO(Config.YOLO_MODEL_PATH)
    return _coco_model


def get_oiv7_model() -> YOLO | None:
    """Lazy-load and cache the 601-class OpenImages V7 YOLO model if configured."""
    global _oiv7_model
    if not Config.YOLO_OIV7_MODEL_PATH:
        return None
    if _oiv7_model is None:
        _oiv7_model = YOLO(Config.YOLO_OIV7_MODEL_PATH)
    return _oiv7_model


def get_world_model() -> YOLOWorld | None:
    """Lazy-load and cache the open-vocabulary YOLO-World model if available."""
    global _world_model, _world_unavailable
    if _world_unavailable or not Config.YOLO_WORLD_MODEL_PATH:
        return None
    if _world_model is None:
        try:
            model = YOLOWorld(Config.YOLO_WORLD_MODEL_PATH)
            model.set_classes(WORLD_DEFAULT_CLASSES)
            _world_model = model
        except Exception:
            _world_unavailable = True
            return None
    return _world_model


def get_pose_model() -> YOLO | None:
    """Lazy-load and cache the YOLO-Pose model for human keypoint analysis."""
    global _pose_model
    if not Config.YOLO_POSE_MODEL_PATH:
        return None
    if _pose_model is None:
        _pose_model = YOLO(Config.YOLO_POSE_MODEL_PATH)
    return _pose_model


def _get_clip_verifier() -> tuple[Any, Any, torch.Tensor] | None:
    """Lazy-load CLIP ViT-B/32 and precompute text embeddings once for fast crop verification."""
    global _clip_model, _clip_preprocess, _clip_text_features
    if openai_clip is None:
        return None
    if _clip_model is None:
        try:
            model, preprocess = openai_clip.load("ViT-B/32", device="cpu")
            model.eval()
            prompts = [f"a top-down or room photo of a {lbl}" for lbl in CLIP_REFINEMENT_LABELS]
            tokens = openai_clip.tokenize(prompts)
            with torch.no_grad():
                feats = model.encode_text(tokens)
                feats = feats / feats.norm(dim=-1, keepdim=True)
            _clip_model = model
            _clip_preprocess = preprocess
            _clip_text_features = feats
        except Exception:
            return None
    return _clip_model, _clip_preprocess, _clip_text_features


def refine_detections_with_clip(cv_image: Any, detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Use zero-shot CLIP on cropped object regions to disambiguate look-alikes
    (e.g., brown notebook vs mobile phone, sticky note vs book, eyeglasses vs scissors).
    """
    verifier = _get_clip_verifier()
    if verifier is None or not detections:
        return detections

    model, preprocess, text_features = verifier
    h, w = cv_image.shape[:2]
    rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)

    to_refine: list[tuple[int, torch.Tensor]] = []
    for idx, det in enumerate(detections):
        if det["object_name"] not in AMBIGUOUS_LABELS:
            continue
        x1, y1, x2, y2 = det["bbox"]
        # Add 10% context padding around the crop
        pw = max(6, int((x2 - x1) * 0.10))
        ph = max(6, int((y2 - y1) * 0.10))
        cx1, cy1 = max(0, x1 - pw), max(0, y1 - ph)
        cx2, cy2 = min(w, x2 + pw), min(h, y2 + ph)
        if cx2 - cx1 < 16 or cy2 - cy1 < 16:
            continue
        crop = Image.fromarray(rgb_image[cy1:cy2, cx1:cx2])
        to_refine.append((idx, preprocess(crop)))

    if not to_refine:
        return detections

    batch = torch.stack([item[1] for item in to_refine])
    with torch.no_grad():
        img_features = model.encode_image(batch)
        img_features = img_features / img_features.norm(dim=-1, keepdim=True)
        probs = (100.0 * img_features @ text_features.T).softmax(dim=-1)

    for row_idx, (det_idx, _) in enumerate(to_refine):
        row_probs = probs[row_idx]
        best_idx = int(torch.argmax(row_probs).item())
        best_prob = float(row_probs[best_idx].item())
        raw_clip_label = CLIP_REFINEMENT_LABELS[best_idx]
        canonical = CLIP_TO_CANONICAL.get(raw_clip_label, raw_clip_label)

        det = detections[det_idx]
        # Accept CLIP refinement when strongly confident (>= 0.45) or correcting a known ambiguous class
        if best_prob >= 0.45:
            # Keep pen vs pencil distinction gentle unless CLIP is very sure
            if det["object_name"] in ("pen", "pencil") and canonical in ("pen", "pencil") and best_prob < 0.75:
                continue
            det["object_name"] = canonical
            det["confidence_score"] = round(max(det["confidence_score"], min(0.98, best_prob)), 4)

    return detections


def is_allowed_filename(filename: str) -> bool:
    """Check whether the uploaded filename has an allowed image extension."""
    if "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in Config.ALLOWED_EXTENSIONS


def _save_normalized_pil_image(pil_img: Image.Image, target_dir: Path, prefix: str) -> Path:
    """Normalize EXIF orientation, convert to RGB JPEG, and save securely with UUID name."""
    target_dir.mkdir(parents=True, exist_ok=True)
    pil_img = ImageOps.exif_transpose(pil_img)
    if pil_img.mode in ("RGBA", "LA", "P"):
        background = Image.new("RGB", pil_img.size, (255, 255, 255))
        if pil_img.mode == "P":
            pil_img = pil_img.convert("RGBA")
        background.paste(pil_img, mask=pil_img.split()[-1] if "A" in pil_img.mode else None)
        pil_img = background
    elif pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")

    filename = f"{prefix}_{uuid.uuid4().hex[:12]}.jpg"
    dest_path = target_dir / filename
    pil_img.save(dest_path, format="JPEG", quality=92, optimize=True)
    return dest_path


def validate_and_save_upload(file_storage: Any, user_id: int) -> Path:
    """Validate an uploaded image via Pillow and save it to static/uploads/."""
    if not file_storage or not file_storage.filename:
        raise ValueError("No image file was provided.")

    if not is_allowed_filename(file_storage.filename):
        allowed = ", ".join(sorted(Config.ALLOWED_EXTENSIONS))
        raise ValueError(f"Unsupported file format. Allowed formats: {allowed}")

    raw_bytes = file_storage.read()
    if not raw_bytes:
        raise ValueError("Uploaded file is empty.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            return _save_normalized_pil_image(img, Config.UPLOAD_FOLDER, f"u{user_id}_mem")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Invalid or corrupted image file.") from exc


def save_webcam_capture(data_url: str, user_id: int) -> Path:
    """Decode a base64 webcam capture data URL, validate with Pillow, and save."""
    if not data_url or "," not in data_url:
        raise ValueError("Invalid webcam capture payload.")

    header, encoded = data_url.split(",", 1)
    if not header.startswith("data:image/"):
        raise ValueError("Webcam payload is not an image.")

    try:
        raw_bytes = base64.b64decode(encoded)
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            return _save_normalized_pil_image(img, Config.UPLOAD_FOLDER, f"u{user_id}_cam")
    except (ValueError, UnidentifiedImageError, OSError) as exc:
        raise ValueError("Could not decode webcam image.") from exc


def _compute_iou(box_a: list[int], box_b: list[int]) -> float:
    """Compute Intersection-over-Union between two [x1, y1, x2, y2] boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0

    area_a = max(1, (box_a[2] - box_a[0]) * (box_a[3] - box_a[1]))
    area_b = max(1, (box_b[2] - box_b[0]) * (box_b[3] - box_b[1]))
    return inter_area / float(area_a + area_b - inter_area)


def _is_same_or_synonymous(name_a: str, name_b: str) -> bool:
    if name_a == name_b:
        return True
    for group in SYNONYMOUS_GROUPS:
        if name_a in group and name_b in group:
            return True
    return False


def _select_cluster_winner(cluster: list[dict[str, Any]]) -> dict[str, Any]:
    """Choose the most accurate label from overlapping multi-model detections."""
    present_names = {d["object_name"] for d in cluster}

    filtered = [
        d
        for d in cluster
        if not any(
            d["object_name"] in PRIORITY_OVERRIDES.get(other_name, set())
            for other_name in present_names
            if other_name != d["object_name"]
        )
    ]
    candidates = filtered or cluster

    best_det = candidates[0]
    best_score = -1.0

    for cand in candidates:
        agreeing_models = {
            d.get("source_model", f"anon_{idx}")
            for idx, d in enumerate(candidates)
            if _is_same_or_synonymous(cand["object_name"], d["object_name"])
        }
        consensus_bonus = 0.15 * max(0, len(agreeing_models) - 1)
        score = cand["confidence_score"] + consensus_bonus
        if score > best_score:
            best_score = score
            best_det = cand

    return best_det


def _merge_detections(raw_detections: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Cluster overlapping detections across COCO, OpenImages V7, and YOLO-World
    and pick one clean, consensus-verified detection per physical object.
    """
    clusters: list[list[dict[str, Any]]] = []
    ordered = sorted(raw_detections, key=lambda d: d["confidence_score"], reverse=True)

    for det in ordered:
        placed = False
        for cluster in clusters:
            anchor = cluster[0]
            iou = _compute_iou(det["bbox"], anchor["bbox"])
            if iou >= 0.45 and (
                _is_same_or_synonymous(det["object_name"], anchor["object_name"])
                or iou >= 0.60
            ):
                cluster.append(det)
                placed = True
                break
        if not placed:
            clusters.append([det])

    merged = [_select_cluster_winner(cluster) for cluster in clusters]
    for det in merged:
        det.pop("source_model", None)

    merged.sort(key=lambda d: d["confidence_score"], reverse=True)
    return merged


def _run_model(
    model: Any, cv_image: Any, source_tag: str, conf_threshold: float, imgsz: int | None = None
) -> list[dict[str, Any]]:
    """Run a single YOLO model and return normalized detection dictionaries."""
    results = model.predict(
        source=cv_image,
        conf=conf_threshold,
        iou=0.45,
        imgsz=imgsz or Config.YOLO_IMAGE_SIZE,
        verbose=False,
    )
    output: list[dict[str, Any]] = []
    if not results:
        return output

    result = results[0]
    names = result.names or {}
    boxes = result.boxes
    if boxes is None:
        return output

    for box in boxes:
        cls_id = int(box.cls[0].item())
        conf = float(box.conf[0].item())
        x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
        label = str(names.get(cls_id, f"object_{cls_id}")).strip().lower()
        output.append(
            {
                "object_name": label,
                "confidence_score": round(conf, 4),
                "bbox": [x1, y1, x2, y2],
                "source_model": source_tag,
            }
        )
    return output


def _draw_detections_on_image(cv_image: Any, detections: list[dict[str, Any]]) -> Any:
    """Draw bounding boxes and labels onto a copy of cv_image."""
    annotated = cv_image.copy()
    for idx, det in enumerate(detections):
        bbox = det.get("bbox")
        if not bbox or len(bbox) != 4 or any(v is None for v in bbox):
            continue
        x1, y1, x2, y2 = [int(v) for v in bbox]
        label = det["object_name"]
        conf = float(det["confidence_score"])

        color = BOX_PALETTE[idx % len(BOX_PALETTE)]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        text = f"{label} {conf * 100:.0f}%"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.45, min(0.8, annotated.shape[1] / 1200.0))
        thickness = 2
        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)

        label_y1 = max(0, y1 - text_h - baseline - 8)
        label_y2 = max(text_h + baseline + 8, y1)
        cv2.rectangle(
            annotated,
            (x1, label_y1),
            (x1 + text_w + 10, label_y2),
            color,
            cv2.FILLED,
        )
        cv2.putText(
            annotated,
            text,
            (x1 + 5, label_y2 - baseline - 3),
            font,
            font_scale,
            (15, 23, 42),
            thickness,
            cv2.LINE_AA,
        )
    return annotated


def render_annotated_image(
    image_path: Path, detections: list[dict[str, Any]], output_path: Path | None = None
) -> Path:
    """Draw bounding boxes and confidence labels on image_path and save to annotated folder."""
    Config.ensure_directories()
    cv_image = cv2.imread(str(image_path))
    if cv_image is None:
        raise ValueError(f"OpenCV could not read image: {image_path}")

    annotated = _draw_detections_on_image(cv_image, detections)
    dest = output_path or (Config.ANNOTATED_FOLDER / f"ann_{image_path.name}")
    cv2.imwrite(str(dest), annotated)
    return dest


def render_highlighted_memory_bytes(
    image_path: Path,
    objects: list[dict[str, Any]],
    search_terms: list[str],
) -> bytes:
    """
    Render the clean original image highlighting ONLY objects matching search_terms.
    Dims non-matching background slightly so the target object stands out clearly.
    """
    cv_image = cv2.imread(str(image_path))
    if cv_image is None:
        raise ValueError(f"OpenCV could not read image: {image_path}")

    lowered = [t.strip().lower() for t in search_terms if t.strip()]
    matched_dets: list[dict[str, Any]] = []
    for obj in objects:
        name = str(obj.get("object_name", "")).lower()
        if not lowered or any(term in name for term in lowered):
            bx1 = obj.get("bbox_x1")
            by1 = obj.get("bbox_y1")
            bx2 = obj.get("bbox_x2")
            by2 = obj.get("bbox_y2")
            if None not in (bx1, by1, bx2, by2):
                matched_dets.append(
                    {
                        "object_name": obj["object_name"],
                        "confidence_score": float(obj.get("confidence_score", 1.0)),
                        "bbox": [int(bx1), int(by1), int(bx2), int(by2)],
                    }
                )

    if not matched_dets:
        ok, buf = cv2.imencode(".jpg", cv_image, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        return buf.tobytes() if ok else b""

    # Subtle spotlight effect: slightly dim background while preserving matched object regions at 100% brightness
    h, w = cv_image.shape[:2]
    dimmed = (cv_image * 0.62).astype(cv_image.dtype)
    for det in matched_dets:
        x1, y1, x2, y2 = det["bbox"]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 > x1 and y2 > y1:
            dimmed[y1:y2, x1:x2] = cv_image[y1:y2, x1:x2]

    highlighted = _draw_detections_on_image(dimmed, matched_dets)
    ok, buf = cv2.imencode(".jpg", highlighted, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return buf.tobytes() if ok else b""


def detect_objects_and_annotate(image_path: Path) -> tuple[list[dict[str, Any]], Path]:
    """
    Run OpenCV preprocessing + 3-model YOLO ensemble + zero-shot CLIP crop refinement
    on image_path, apply consensus-based merging, and save the annotated image.
    """
    Config.ensure_directories()

    cv_image = cv2.imread(str(image_path))
    if cv_image is None:
        raise ValueError(f"OpenCV could not read image: {image_path}")

    conf = Config.YOLO_CONFIDENCE_THRESHOLD
    raw_detections = _run_model(get_yolo_model(), cv_image, "coco", conf)

    oiv7_model = get_oiv7_model()
    if oiv7_model is not None:
        raw_detections.extend(_run_model(oiv7_model, cv_image, "oiv7", conf))

    world_model = get_world_model()
    if world_model is not None:
        raw_detections.extend(_run_model(world_model, cv_image, "world", min(conf, 0.18)))

    detections = _merge_detections(raw_detections)
    detections = refine_detections_with_clip(cv_image, detections)
    annotated_path = render_annotated_image(image_path, detections)
    return detections, annotated_path


def detect_pose_people(cv_image: Any, imgsz: int = 480, conf: float = 0.30) -> list[dict[str, Any]]:
    """
    Detect people and their 17 COCO pose keypoints using YOLO-Pose.
    Used exclusively for anonymous tracking and wrist/hand interaction analysis.
    """
    pose_model = get_pose_model()
    if pose_model is None:
        return []

    results = pose_model.predict(
        source=cv_image,
        conf=conf,
        iou=0.45,
        imgsz=imgsz,
        verbose=False,
    )
    people: list[dict[str, Any]] = []
    if not results:
        return people

    result = results[0]
    boxes = result.boxes
    kpts = result.keypoints
    if boxes is None:
        return people

    xy_list = kpts.xy.tolist() if kpts is not None and kpts.xy is not None else []
    kconf_list = kpts.conf.tolist() if kpts is not None and kpts.conf is not None else []

    for idx, box in enumerate(boxes):
        x1, y1, x2, y2 = [int(round(v)) for v in box.xyxy[0].tolist()]
        box_conf = float(box.conf[0].item())
        keypoints = []
        if idx < len(xy_list):
            pts = xy_list[idx]
            confs = kconf_list[idx] if idx < len(kconf_list) else [1.0] * len(pts)
            for kp_xy, kp_c in zip(pts, confs):
                keypoints.append([float(kp_xy[0]), float(kp_xy[1]), float(kp_c)])

        people.append(
            {
                "object_name": "person",
                "confidence_score": round(box_conf, 4),
                "bbox": [x1, y1, x2, y2],
                "keypoints": keypoints,
            }
        )
    return people


def detect_frame_objects(
    cv_image: Any,
    high_recall: bool = False,
    imgsz: int | None = None,
) -> list[dict[str, Any]]:
    """
    Fast, accurate object detection for real-time webcam monitoring.
    - high_recall=False: single fast YOLO-World pass at 640px (~189ms CPU) covering everyday objects.
    - high_recall=True: YOLO-World + OpenImages V7 + CLIP crop verification for maximum accuracy.
    """
    conf = Config.YOLO_CONFIDENCE_THRESHOLD
    size = imgsz or (Config.YOLO_IMAGE_SIZE if high_recall else 640)

    world = get_world_model()
    if world is not None:
        raw = _run_model(world, cv_image, "world", min(conf, 0.22), imgsz=size)
    else:
        raw = _run_model(get_yolo_model(), cv_image, "coco", conf, imgsz=size)

    if high_recall:
        raw.extend(_run_model(get_yolo_model(), cv_image, "coco", conf, imgsz=size))
        oiv7 = get_oiv7_model()
        if oiv7 is not None:
            raw.extend(_run_model(oiv7, cv_image, "oiv7", conf, imgsz=size))

    raw = [d for d in raw if d["object_name"] != "person"]
    merged = _merge_detections(raw)
    if high_recall and merged:
        merged = refine_detections_with_clip(cv_image, merged)
    return merged
