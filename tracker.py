"""
tracker.py
ByteTrack-style two-stage multi-object & anonymous person tracker.
Associates detections across frames using IoU + centroid proximity via
scipy.optimize.linear_sum_assignment, maintaining persistent tracking IDs,
velocities, and disappearance/reappearance states.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import math
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment


def _bbox_center(bbox: list[int]) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def _bbox_iou(a: list[int], b: list[int]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    iw = max(0, x2 - x1)
    ih = max(0, y2 - y1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


@dataclass
class TrackState:
    """State of a tracked person or physical object across video frames."""

    track_id: str
    label: str
    bbox: list[int]
    confidence: float
    is_person: bool = False
    keypoints: list[list[float]] = field(default_factory=list)
    velocity: tuple[float, float] = (0.0, 0.0)
    hits: int = 1
    missed_frames: int = 0
    status: str = "active"  # active | occluded | missing
    current_zone: str = "Monitored Room"
    stable_zone: str | None = None
    pending_zone: str | None = None
    pending_zone_count: int = 0
    appeared_logged: bool = False
    disappeared_logged: bool = False
    db_object_id: int | None = None
    last_seen: datetime = field(default_factory=datetime.now)

    def predict_bbox(self) -> list[int]:
        """Linear constant-velocity projection for smoother association."""
        vx, vy = self.velocity
        return [
            int(round(self.bbox[0] + vx * 0.5)),
            int(round(self.bbox[1] + vy * 0.5)),
            int(round(self.bbox[2] + vx * 0.5)),
            int(round(self.bbox[3] + vy * 0.5)),
        ]

    def update(self, det: dict[str, Any], zone_name: str, now: datetime) -> None:
        old_cx, old_cy = _bbox_center(self.bbox)
        new_bbox = det["bbox"]
        new_cx, new_cy = _bbox_center(new_bbox)

        self.velocity = (0.6 * (new_cx - old_cx) + 0.4 * self.velocity[0],
                         0.6 * (new_cy - old_cy) + 0.4 * self.velocity[1])
        self.bbox = new_bbox
        self.confidence = float(det["confidence_score"])
        self.keypoints = det.get("keypoints", [])
        self.hits += 1
        self.missed_frames = 0
        self.status = "active"
        self.current_zone = zone_name
        self.last_seen = now


class ByteStyleTracker:
    """
    Two-stage (high-confidence then low-confidence) multi-object tracker.
    Maintains separate ID namespaces for anonymous people (Person-1, Person-2...)
    and household objects (keys#1, laptop#1, mobile phone#1...).
    """

    def __init__(
        self,
        high_conf_thresh: float = 0.35,
        max_missed_person: int = 5,
        max_missed_object: int = 6,
    ) -> None:
        self.high_conf_thresh = high_conf_thresh
        self.max_missed_person = max_missed_person
        self.max_missed_object = max_missed_object
        self.person_tracks: dict[str, TrackState] = {}
        self.object_tracks: dict[str, TrackState] = {}
        self._person_seq = 0
        self._object_seq: dict[str, int] = {}

    def _next_person_id(self) -> str:
        self._person_seq += 1
        return f"Person-{self._person_seq}"

    def _next_object_id(self, label: str) -> str:
        clean = label.strip().lower()
        count = self._object_seq.get(clean, 0) + 1
        self._object_seq[clean] = count
        return f"{clean}#{count}"

    def _associate(
        self,
        tracks: list[TrackState],
        detections: list[dict[str, Any]],
        frame_diag: float,
        require_same_label: bool,
        max_norm_dist: float = 0.18,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        """Match detections to predicted tracks via Hungarian assignment."""
        if not tracks or not detections:
            return [], list(range(len(tracks))), list(range(len(detections)))

        cost = np.full((len(tracks), len(detections)), 1e6, dtype=np.float32)
        for ti, tr in enumerate(tracks):
            pred = tr.predict_bbox()
            pcx, pcy = _bbox_center(pred)
            for di, det in enumerate(detections):
                if require_same_label and tr.label != det["object_name"]:
                    continue
                iou = _bbox_iou(pred, det["bbox"])
                dcx, dcy = _bbox_center(det["bbox"])
                norm_dist = math.hypot(dcx - pcx, dcy - pcy) / max(1.0, frame_diag)
                if iou >= 0.10 or norm_dist <= max_norm_dist:
                    score = iou * 0.65 + max(0.0, 1.0 - norm_dist / max(0.1, max_norm_dist)) * 0.35
                    cost[ti, di] = 1.0 - score

        row_idx, col_idx = linear_sum_assignment(cost)
        matched: list[tuple[int, int]] = []
        matched_t = set()
        matched_d = set()
        for r, c in zip(row_idx, col_idx):
            if cost[r, c] < 0.99:
                matched.append((int(r), int(c)))
                matched_t.add(int(r))
                matched_d.add(int(c))

        unmatched_t = [i for i in range(len(tracks)) if i not in matched_t]
        unmatched_d = [i for i in range(len(detections)) if i not in matched_d]
        return matched, unmatched_t, unmatched_d

    def _step_pool(
        self,
        pool: dict[str, TrackState],
        detections: list[dict[str, Any]],
        zones_for_dets: list[str],
        frame_width: int,
        frame_height: int,
        is_person: bool,
        allow_missing_aging: bool,
        now: datetime,
    ) -> dict[str, list[TrackState]]:
        frame_diag = math.hypot(frame_width, frame_height)
        high_idx = [i for i, d in enumerate(detections) if d["confidence_score"] >= self.high_conf_thresh]
        low_idx = [i for i, d in enumerate(detections) if d["confidence_score"] < self.high_conf_thresh]

        all_tracks = list(pool.values())
        active_or_occluded = [t for t in all_tracks if t.status != "missing"]
        missing_tracks = [t for t in all_tracks if t.status == "missing"]

        reappeared: list[TrackState] = []
        newly_created: list[TrackState] = []

        # Stage 1: High-confidence detections vs active/occluded tracks
        high_dets = [detections[i] for i in high_idx]
        matched_1, unm_t1, unm_d1 = self._associate(
            active_or_occluded, high_dets, frame_diag, require_same_label=not is_person
        )
        matched_track_ids = set()
        for ti, di_local in matched_1:
            di = high_idx[di_local]
            tr = active_or_occluded[ti]
            tr.update(detections[di], zones_for_dets[di], now)
            matched_track_ids.add(tr.track_id)

        # Stage 2: ByteTrack second pass — remaining tracks vs low-confidence detections
        rem_tracks = [active_or_occluded[i] for i in unm_t1]
        low_dets = [detections[i] for i in low_idx]
        matched_2, unm_t2, unm_d2 = self._associate(
            rem_tracks, low_dets, frame_diag, require_same_label=not is_person
        )
        for ti, di_local in matched_2:
            di = low_idx[di_local]
            tr = rem_tracks[ti]
            tr.update(detections[di], zones_for_dets[di], now)
            matched_track_ids.add(tr.track_id)

        # Stage 3 (Objects only): Fast cross-room relocation matching between remaining same-label tracks & high-conf dets
        rem_high_indices = [high_idx[i] for i in unm_d1]
        still_unmatched_active = [t for t in active_or_occluded if t.track_id not in matched_track_ids]
        if not is_person and still_unmatched_active and rem_high_indices:
            rem_high_dets = [detections[i] for i in rem_high_indices]
            matched_3, _, unm_d3 = self._associate(
                still_unmatched_active,
                rem_high_dets,
                frame_diag,
                require_same_label=True,
                max_norm_dist=0.85,
            )
            for ti, di_local in matched_3:
                di = rem_high_indices[di_local]
                tr = still_unmatched_active[ti]
                tr.update(detections[di], zones_for_dets[di], now)
                matched_track_ids.add(tr.track_id)
            rem_high_indices = [rem_high_indices[i] for i in unm_d3]

        # Remaining high-confidence detections can revive a missing track (reappearance!)
        if missing_tracks and rem_high_indices:
            rem_high_dets = [detections[i] for i in rem_high_indices]
            matched_rev, _, unm_rev_d = self._associate(
                missing_tracks,
                rem_high_dets,
                frame_diag,
                require_same_label=not is_person,
                max_norm_dist=0.85 if not is_person else 0.30,
            )
            for ti, di_local in matched_rev:
                di = rem_high_indices[di_local]
                tr = missing_tracks[ti]
                tr.update(detections[di], zones_for_dets[di], now)
                if tr.disappeared_logged:
                    tr.disappeared_logged = False
                    reappeared.append(tr)
                matched_track_ids.add(tr.track_id)
            rem_high_indices = [rem_high_indices[i] for i in unm_rev_d]

        # Also allow remaining low-conf detections to revive if label & zone match closely
        rem_low_indices = [low_idx[i] for i in unm_d2]

        # Create new tracks for truly unmatched high-confidence detections (or clear new objects >= 0.22)
        for di in rem_high_indices + rem_low_indices:
            det = detections[di]
            if det["confidence_score"] < (0.30 if is_person else 0.20):
                continue
            tid = self._next_person_id() if is_person else self._next_object_id(det["object_name"])
            tr = TrackState(
                track_id=tid,
                label=det["object_name"],
                bbox=det["bbox"],
                confidence=float(det["confidence_score"]),
                is_person=is_person,
                keypoints=det.get("keypoints", []),
                current_zone=zones_for_dets[di],
                last_seen=now,
            )
            pool[tid] = tr
            newly_created.append(tr)

        # Age unmatched tracks
        newly_missing: list[TrackState] = []
        max_missed = self.max_missed_person if is_person else self.max_missed_object
        if allow_missing_aging:
            for tr in active_or_occluded:
                if tr.track_id in matched_track_ids:
                    continue
                tr.missed_frames += 1
                if tr.missed_frames >= max_missed:
                    if tr.status != "missing":
                        tr.status = "missing"
                        newly_missing.append(tr)
                else:
                    tr.status = "occluded"

        return {
            "active": [t for t in pool.values() if t.status == "active"],
            "reappeared": reappeared,
            "newly_missing": newly_missing,
            "newly_created": newly_created,
        }

    def update(
        self,
        person_detections: list[dict[str, Any]],
        person_zones: list[str],
        object_detections: list[dict[str, Any]],
        object_zones: list[str],
        frame_width: int,
        frame_height: int,
        age_objects: bool = True,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Advance tracker state for one processed frame."""
        ts = now or datetime.now()
        person_step = self._step_pool(
            self.person_tracks,
            person_detections,
            person_zones,
            frame_width,
            frame_height,
            is_person=True,
            allow_missing_aging=True,
            now=ts,
        )
        object_step = self._step_pool(
            self.object_tracks,
            object_detections,
            object_zones,
            frame_width,
            frame_height,
            is_person=False,
            allow_missing_aging=age_objects,
            now=ts,
        )
        return {"people": person_step, "objects": object_step}
