"""
zones.py
Room mapping and spatial zone detection for Visual Memory Assistant.
Maps normalized bounding-box coordinates to user-configured room zones
(e.g., Table, Couch, Bed, Shelf, Door, Cupboard).
"""

from __future__ import annotations

from typing import Any

import cv2


DEFAULT_ZONE_PALETTE = [
    "#38bdf8",  # Sky
    "#34d399",  # Emerald
    "#fbbf24",  # Amber
    "#f472b6",  # Pink
    "#a78bfa",  # Violet
    "#fb7185",  # Rose
]


def _hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    """Convert '#RRGGBB' hex string into OpenCV BGR tuple."""
    clean = (hex_color or "#38bdf8").lstrip("#")
    if len(clean) != 6:
        return (248, 189, 56)
    try:
        r = int(clean[0:2], 16)
        g = int(clean[2:4], 16)
        b = int(clean[4:6], 16)
        return (b, g, r)
    except ValueError:
        return (248, 189, 56)


def _rect_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def map_bbox_to_zone(
    bbox: list[int],
    frame_width: int,
    frame_height: int,
    zones: list[dict[str, Any]],
) -> str:
    """
    Determine which configured room zone an object or person occupies.
    Checks bottom-center anchor first (best for items resting on furniture),
    then box center, then highest IoU overlap (>= 0.15).
    """
    if not zones:
        return "Monitored Room"

    fw = max(1, int(frame_width))
    fh = max(1, int(frame_height))
    nx1 = max(0.0, min(1.0, bbox[0] / fw))
    ny1 = max(0.0, min(1.0, bbox[1] / fh))
    nx2 = max(0.0, min(1.0, bbox[2] / fw))
    ny2 = max(0.0, min(1.0, bbox[3] / fh))

    cx = (nx1 + nx2) / 2.0
    cy = (ny1 + ny2) / 2.0
    # Resting point slightly above bottom edge (85% down the box)
    ry = ny1 + (ny2 - ny1) * 0.85

    # 1. Bottom-center containment (smallest containing zone wins for nested zones)
    bottom_matches = [
        z for z in zones if z["x1"] <= cx <= z["x2"] and z["y1"] <= ry <= z["y2"]
    ]
    if bottom_matches:
        bottom_matches.sort(key=lambda z: (z["x2"] - z["x1"]) * (z["y2"] - z["y1"]))
        return str(bottom_matches[0]["zone_name"])

    # 2. Geometric center containment
    center_matches = [
        z for z in zones if z["x1"] <= cx <= z["x2"] and z["y1"] <= cy <= z["y2"]
    ]
    if center_matches:
        center_matches.sort(key=lambda z: (z["x2"] - z["x1"]) * (z["y2"] - z["y1"]))
        return str(center_matches[0]["zone_name"])

    # 3. Fallback IoU overlap
    best_zone = None
    best_iou = 0.15
    obj_rect = (nx1, ny1, nx2, ny2)
    for z in zones:
        iou = _rect_iou(obj_rect, (z["x1"], z["y1"], z["x2"], z["y2"]))
        if iou > best_iou:
            best_iou = iou
            best_zone = z

    return str(best_zone["zone_name"]) if best_zone else "Unmapped Area"


def draw_zones_overlay(frame: Any, zones: list[dict[str, Any]]) -> Any:
    """Render semi-transparent zone rectangles and labels onto an OpenCV BGR image."""
    if not zones:
        return frame

    h, w = frame.shape[:2]
    overlay = frame.copy()

    for idx, zone in enumerate(zones):
        color = _hex_to_bgr(zone.get("color") or DEFAULT_ZONE_PALETTE[idx % len(DEFAULT_ZONE_PALETTE)])
        x1 = int(round(zone["x1"] * w))
        y1 = int(round(zone["y1"] * h))
        x2 = int(round(zone["x2"] * w))
        y2 = int(round(zone["y2"] * h))

        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, cv2.FILLED)

    blended = cv2.addWeighted(overlay, 0.14, frame, 0.86, 0)

    for idx, zone in enumerate(zones):
        color = _hex_to_bgr(zone.get("color") or DEFAULT_ZONE_PALETTE[idx % len(DEFAULT_ZONE_PALETTE)])
        x1 = int(round(zone["x1"] * w))
        y1 = int(round(zone["y1"] * h))
        x2 = int(round(zone["x2"] * w))
        y2 = int(round(zone["y2"] * h))

        cv2.rectangle(blended, (x1, y1), (x2, y2), color, 2)
        label = str(zone["zone_name"])
        cv2.putText(
            blended,
            label,
            (x1 + 6, max(18, y1 + 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    return blended
