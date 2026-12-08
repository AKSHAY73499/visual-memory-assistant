"""
activity_analyzer.py
Temporal confirmation, object movement event detection, YOLO-Pose human-object
interaction analysis, and privacy-preserving evidence snapshot generation.
"""

from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path
from typing import Any
import uuid

import cv2

from config import Config
import database as db
from tracker import TrackState
from zones import draw_zones_overlay


# COCO 17-keypoint indices used by YOLOv8-Pose
KP_NOSE = 0
KP_L_EYE = 1
KP_R_EYE = 2
KP_L_EAR = 3
KP_R_EAR = 4
KP_L_SHOULDER = 5
KP_R_SHOULDER = 6
KP_L_ELBOW = 7
KP_R_ELBOW = 8
KP_L_WRIST = 9
KP_R_WRIST = 10

# Skeleton bone connections for visual rendering
POSE_SKELETON = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
]


def _center(bbox: list[int]) -> tuple[float, float]:
    return ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0)


def _point_to_bbox_distance(px: float, py: float, bbox: list[int]) -> float:
    """Euclidean distance from point (px, py) to the nearest point on/in bbox."""
    dx = max(bbox[0] - px, 0.0, px - bbox[2])
    dy = max(bbox[1] - py, 0.0, py - bbox[3])
    return math.hypot(dx, dy)


def _blur_person_head(frame: Any, person: TrackState) -> None:
    """Privacy safeguard: blur head/face area on saved evidence snapshots."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = person.bbox
    box_h = max(1, y2 - y1)
    box_w = max(1, x2 - x1)

    head_pts = [
        kp for idx, kp in enumerate(person.keypoints)
        if idx in (KP_NOSE, KP_L_EYE, KP_R_EYE, KP_L_EAR, KP_R_EAR) and kp[2] >= 0.35
    ]
    if head_pts:
        xs = [p[0] for p in head_pts]
        ys = [p[1] for p in head_pts]
        pad = max(18, int(box_h * 0.12))
        hx1 = max(0, int(min(xs)) - pad)
        hy1 = max(0, int(min(ys)) - pad)
        hx2 = min(w, int(max(xs)) + pad)
        hy2 = min(h, int(max(ys)) + pad)
    else:
        hx1 = max(0, x1 + int(box_w * 0.15))
        hx2 = min(w, x2 - int(box_w * 0.15))
        hy1 = max(0, y1)
        hy2 = min(h, y1 + int(box_h * 0.24))

    if hx2 > hx1 + 4 and hy2 > hy1 + 4:
        roi = frame[hy1:hy2, hx1:hx2]
        frame[hy1:hy2, hx1:hx2] = cv2.GaussianBlur(roi, (31, 31), 15)


def render_evidence_frame(
    frame: Any,
    zones: list[dict[str, Any]],
    person_tracks: list[TrackState],
    object_tracks: list[TrackState],
    blur_faces: bool = True,
    banner_text: str | None = None,
) -> Any:
    """Annotate frame with zones, anonymous person skeletons/IDs, and tracked objects."""
    annotated = draw_zones_overlay(frame.copy(), zones)

    for p in person_tracks:
        if p.status == "missing":
            continue
        if blur_faces:
            _blur_person_head(annotated, p)

        x1, y1, x2, y2 = p.bbox
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (16, 185, 129), 2)
        label = f"{p.track_id} ({p.current_zone})"
        cv2.putText(
            annotated,
            label,
            (x1 + 4, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (16, 185, 129),
            2,
            cv2.LINE_AA,
        )

        kps = p.keypoints
        if kps:
            for a, b in POSE_SKELETON:
                if a < len(kps) and b < len(kps) and kps[a][2] > 0.35 and kps[b][2] > 0.35:
                    pt_a = (int(kps[a][0]), int(kps[a][1]))
                    pt_b = (int(kps[b][0]), int(kps[b][1]))
                    cv2.line(annotated, pt_a, pt_b, (52, 211, 153), 2)
            for kp_idx in (KP_L_WRIST, KP_R_WRIST):
                if kp_idx < len(kps) and kps[kp_idx][2] > 0.35:
                    cv2.circle(
                        annotated,
                        (int(kps[kp_idx][0]), int(kps[kp_idx][1])),
                        5,
                        (56, 189, 248),
                        cv2.FILLED,
                    )

    for obj in object_tracks:
        if obj.status == "missing":
            continue
        x1, y1, x2, y2 = obj.bbox
        color = (56, 189, 248) if obj.status == "active" else (251, 191, 36)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        tag = f"{obj.track_id} @ {obj.current_zone} {obj.confidence * 100:.0f}%"
        cv2.putText(
            annotated,
            tag,
            (x1 + 4, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
            cv2.LINE_AA,
        )

    if banner_text:
        cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 30), (15, 23, 42), cv2.FILLED)
        cv2.putText(
            annotated,
            banner_text[:95],
            (10, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (248, 250, 252),
            1,
            cv2.LINE_AA,
        )
    return annotated


def _save_evidence_snapshot(user_id: int, annotated_frame: Any, prefix: str) -> str:
    """Persist an event-only JPEG snapshot to static/events/ and return relative static path."""
    Config.ensure_directories()
    filename = f"evt_u{user_id}_{prefix}_{uuid.uuid4().hex[:10]}.jpg"
    dest_path = Config.EVENT_FOLDER / filename
    cv2.imwrite(str(dest_path), annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return dest_path.relative_to(Config.STATIC_DIR).as_posix()


class ActivityAnalyzer:
    """
    Stateful per-session analyzer turning raw track updates into confirmed
    object movement events and pose-verified human-object interactions.
    """

    def __init__(self, user_id: int, blur_faces: bool = True) -> None:
        self.user_id = user_id
        self.blur_faces = blur_faces
        self._interaction_cooldowns: dict[tuple[str, str, str], datetime] = {}
        self._prev_person_obj_dist: dict[tuple[str, str], float] = {}
        self._carrying_counts: dict[tuple[str, str], int] = {}

    def _cooldown_ok(self, key: tuple[str, str, str], now: datetime, seconds: float = 8.0) -> bool:
        last = self._interaction_cooldowns.get(key)
        if last and (now - last).total_seconds() < seconds:
            return False
        self._interaction_cooldowns[key] = now
        return True

    def _evaluate_person_object_evidence(
        self, person: TrackState, obj: TrackState
    ) -> tuple[float, str | None]:
        """
        Compute visual evidence confidence [0..1] that person is interacting with obj,
        using YOLO-Pose wrists/elbows + bounding-box motion correlation.
        Returns (confidence, suggested_activity).
        """
        px1, py1, px2, py2 = person.bbox
        p_height = max(40.0, float(py2 - py1))
        p_cx, p_cy = _center(person.bbox)
        o_cx, o_cy = _center(obj.bbox)

        center_dist_norm = math.hypot(p_cx - o_cx, p_cy - o_cy) / p_height

        # Check wrist keypoints (left=9, right=10)
        best_wrist_dist = float("inf")
        for kp_idx in (KP_L_WRIST, KP_R_WRIST):
            if kp_idx < len(person.keypoints):
                wx, wy, wconf = person.keypoints[kp_idx]
                if wconf >= 0.30:
                    d = _point_to_bbox_distance(wx, wy, obj.bbox) / p_height
                    best_wrist_dist = min(best_wrist_dist, d)

        #Fallback to person bbox proximity only at lower confidence if wrist occluded
        box_dist_norm = _point_to_bbox_distance(o_cx, o_cy, person.bbox) / p_height

        pair_key = (person.track_id, obj.track_id)
        prev_dist = self._prev_person_obj_dist.get(pair_key)
        self._prev_person_obj_dist[pair_key] = center_dist_norm

        p_speed = math.hypot(*person.velocity)
        o_speed = math.hypot(*obj.velocity)

        # Cohesive motion check (carrying)
        same_direction = False
        if p_speed > 2.5 and o_speed > 2.0:
            dot = person.velocity[0] * obj.velocity[0] + person.velocity[1] * obj.velocity[1]
            cos_sim = dot / max(1e-5, p_speed * o_speed)
            same_direction = cos_sim > 0.45

        if best_wrist_dist <= 0.24:
            score = min(0.95, 0.72 + (0.24 - best_wrist_dist) + (0.08 if obj.confidence >= 0.35 else 0.0))
            if same_direction:
                self._carrying_counts[pair_key] = self._carrying_counts.get(pair_key, 0) + 1
                if self._carrying_counts[pair_key] >= 2:
                    return score, "carrying"
                return score, "picking_up"
            self._carrying_counts[pair_key] = 0
            return score, "interacting"

        if box_dist_norm <= 0.08 and same_direction:
            self._carrying_counts[pair_key] = self._carrying_counts.get(pair_key, 0) + 1
            score = 0.64 if self._carrying_counts[pair_key] >= 2 else 0.56
            return score, ("carrying" if self._carrying_counts[pair_key] >= 2 else "picking_up")

        self._carrying_counts[pair_key] = 0

        if (
            prev_dist is not None
            and prev_dist - center_dist_norm > 0.08
            and center_dist_norm < 1.1
            and best_wrist_dist < 0.55
        ):
            return 0.60, "approaching"

        return 0.0, None

    def process_step(
        self,
        frame: Any,
        zones: list[dict[str, Any]],
        tracker_step: dict[str, Any],
        all_people: list[TrackState],
        all_objects: list[TrackState],
        persist_to_db: bool = True,
        now: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """
        Analyze confirmed state changes and interactions from one tracked frame.
        Returns a list of newly emitted event dictionaries.
        """
        ts = now or datetime.now()
        emitted_events: list[dict[str, Any]] = []

        def emit_snapshot(prefix: str, banner: str) -> str:
            rendered = render_evidence_frame(
                frame, zones, all_people, all_objects, blur_faces=self.blur_faces, banner_text=banner
            )
            return _save_evidence_snapshot(self.user_id, rendered, prefix)

        # 1. Person Room Entry / Exit
        for p in tracker_step["people"]["active"]:
            if not p.appeared_logged and p.hits >= 2:
                p.appeared_logged = True
                ev_img = emit_snapshot("enter", f"{p.track_id} entered {p.current_zone}") if persist_to_db else None
                if persist_to_db:
                    db.record_person_event(
                        user_id=self.user_id,
                        anonymous_person_track_id=p.track_id,
                        event_type="entered_room",
                        location_zone=p.current_zone,
                        confidence_score=p.confidence,
                        evidence_image=ev_img,
                        details=f"Detected near {p.current_zone}",
                    )
                emitted_events.append(
                    {
                        "category": "person",
                        "event_type": "entered_room",
                        "actor": p.track_id,
                        "location": p.current_zone,
                        "confidence_score": p.confidence,
                        "evidence_image": ev_img,
                        "timestamp": ts,
                    }
                )

        for p in tracker_step["people"]["newly_missing"]:
            if p.appeared_logged and not p.disappeared_logged:
                p.disappeared_logged = True
                ev_img = emit_snapshot("exit", f"{p.track_id} left {p.current_zone}") if persist_to_db else None
                if persist_to_db:
                    db.record_person_event(
                        user_id=self.user_id,
                        anonymous_person_track_id=p.track_id,
                        event_type="left_room",
                        location_zone=p.current_zone,
                        confidence_score=p.confidence,
                        evidence_image=ev_img,
                        details=f"Last seen near {p.current_zone}",
                    )
                emitted_events.append(
                    {
                        "category": "person",
                        "event_type": "left_room",
                        "actor": p.track_id,
                        "location": p.current_zone,
                        "confidence_score": p.confidence,
                        "evidence_image": ev_img,
                        "timestamp": ts,
                    }
                )

        # 2. Object Appearance, Reappearance, Disappearance & Temporally Stabilized Movement
        for obj in tracker_step["objects"]["active"]:
            if not obj.appeared_logged and obj.hits >= 2:
                obj.appeared_logged = True
                obj.stable_zone = obj.current_zone
                ev_img = emit_snapshot("obj", f"{obj.label} detected at {obj.current_zone}") if persist_to_db else None
                if persist_to_db:
                    obj_id = db.upsert_object_state(
                        user_id=self.user_id,
                        track_key=obj.track_id,
                        object_name=obj.label,
                        current_location=obj.current_zone,
                        tracking_status="active",
                        confidence_score=obj.confidence,
                        last_evidence_image=ev_img,
                    )
                    obj.db_object_id = obj_id
                    db.record_object_event(
                        user_id=self.user_id,
                        object_name=obj.label,
                        current_location=obj.current_zone,
                        event_type="appeared",
                        confidence_score=obj.confidence,
                        object_id=obj_id,
                        evidence_image=ev_img,
                        is_confirmed=True,
                    )
                emitted_events.append(
                    {
                        "category": "object",
                        "event_type": "appeared",
                        "object_name": obj.label,
                        "previous_location": None,
                        "current_location": obj.current_zone,
                        "confidence_score": obj.confidence,
                        "evidence_image": ev_img,
                        "timestamp": ts,
                    }
                )
                continue

            if not obj.appeared_logged:
                continue

            # Temporal stabilization before confirming movement between zones
            if obj.stable_zone and obj.current_zone != obj.stable_zone:
                if obj.pending_zone == obj.current_zone:
                    obj.pending_zone_count += 1
                else:
                    obj.pending_zone = obj.current_zone
                    obj.pending_zone_count = 1

                if obj.pending_zone_count >= Config.STABILITY_FRAMES:
                    prev_zone = obj.stable_zone
                    new_zone = obj.current_zone
                    obj.stable_zone = new_zone
                    obj.pending_zone = None
                    obj.pending_zone_count = 0

                    ev_img = (
                        emit_snapshot("moved", f"{obj.label} moved: {prev_zone} -> {new_zone}")
                        if persist_to_db
                        else None
                    )
                    if persist_to_db:
                        obj_id = db.upsert_object_state(
                            user_id=self.user_id,
                            track_key=obj.track_id,
                            object_name=obj.label,
                            current_location=new_zone,
                            previous_location=prev_zone,
                            tracking_status="active",
                            confidence_score=obj.confidence,
                            last_evidence_image=ev_img,
                        )
                        obj.db_object_id = obj_id
                        db.record_object_event(
                            user_id=self.user_id,
                            object_name=obj.label,
                            previous_location=prev_zone,
                            current_location=new_zone,
                            event_type="moved",
                            confidence_score=obj.confidence,
                            object_id=obj_id,
                            evidence_image=ev_img,
                            is_confirmed=True,
                        )
                    emitted_events.append(
                        {
                            "category": "object",
                            "event_type": "moved",
                            "object_name": obj.label,
                            "previous_location": prev_zone,
                            "current_location": new_zone,
                            "confidence_score": obj.confidence,
                            "evidence_image": ev_img,
                            "timestamp": ts,
                        }
                    )

                    # Check if an anonymous person has strong visual evidence of placing it here
                    for p in all_people:
                        if p.status != "active":
                            continue
                        ev_score, _ = self._evaluate_person_object_evidence(p, obj)
                        if ev_score >= Config.MIN_INTERACTION_CONFIDENCE:
                            if persist_to_db:
                                db.record_person_event(
                                    user_id=self.user_id,
                                    anonymous_person_track_id=p.track_id,
                                    event_type="placing",
                                    associated_object_id=obj.db_object_id,
                                    associated_object_name=obj.label,
                                    location_zone=new_zone,
                                    confidence_score=ev_score,
                                    evidence_image=ev_img,
                                    details=f"Placed {obj.label} at {new_zone} (from {prev_zone})",
                                )
                            emitted_events.append(
                                {
                                    "category": "person",
                                    "event_type": "placing",
                                    "actor": p.track_id,
                                    "object_name": obj.label,
                                    "location": new_zone,
                                    "confidence_score": ev_score,
                                    "evidence_image": ev_img,
                                    "timestamp": ts,
                                }
                            )
                            break
            else:
                obj.pending_zone = None
                obj.pending_zone_count = 0

        for obj in tracker_step["objects"]["reappeared"]:
            if not obj.appeared_logged:
                continue
            ev_img = emit_snapshot("reappear", f"{obj.label} reappeared at {obj.current_zone}") if persist_to_db else None
            if persist_to_db:
                obj_id = db.upsert_object_state(
                    user_id=self.user_id,
                    track_key=obj.track_id,
                    object_name=obj.label,
                    current_location=obj.current_zone,
                    tracking_status="active",
                    confidence_score=obj.confidence,
                    last_evidence_image=ev_img,
                )
                obj.db_object_id = obj_id
                db.record_object_event(
                    user_id=self.user_id,
                    object_name=obj.label,
                    previous_location=obj.stable_zone,
                    current_location=obj.current_zone,
                    event_type="reappeared",
                    confidence_score=obj.confidence,
                    object_id=obj_id,
                    evidence_image=ev_img,
                    is_confirmed=True,
                )
            obj.stable_zone = obj.current_zone
            emitted_events.append(
                {
                    "category": "object",
                    "event_type": "reappeared",
                    "object_name": obj.label,
                    "current_location": obj.current_zone,
                    "confidence_score": obj.confidence,
                    "evidence_image": ev_img,
                    "timestamp": ts,
                }
            )

        for obj in tracker_step["objects"]["newly_missing"]:
            if obj.appeared_logged and not obj.disappeared_logged:
                obj.disappeared_logged = True
                loc = obj.stable_zone or obj.current_zone
                ev_img = emit_snapshot("missing", f"{obj.label} disappeared from {loc}") if persist_to_db else None
                if persist_to_db:
                    obj_id = db.upsert_object_state(
                        user_id=self.user_id,
                        track_key=obj.track_id,
                        object_name=obj.label,
                        current_location=loc,
                        tracking_status="missing",
                        confidence_score=obj.confidence,
                        last_evidence_image=ev_img,
                    )
                    obj.db_object_id = obj_id
                    db.record_object_event(
                        user_id=self.user_id,
                        object_name=obj.label,
                        previous_location=loc,
                        current_location=loc,
                        event_type="disappeared",
                        confidence_score=obj.confidence,
                        object_id=obj_id,
                        evidence_image=ev_img,
                        is_confirmed=True,
                    )
                emitted_events.append(
                    {
                        "category": "object",
                        "event_type": "disappeared",
                        "object_name": obj.label,
                        "current_location": loc,
                        "confidence_score": obj.confidence,
                        "evidence_image": ev_img,
                        "timestamp": ts,
                    }
                )

        # 3. Real-time Pose-Based Human-Object Interaction (strict evidence threshold)
        for p in all_people:
            if p.status != "active":
                continue
            for obj in all_objects:
                if obj.status != "active" or not obj.appeared_logged:
                    continue
                score, action = self._evaluate_person_object_evidence(p, obj)
                if action and score >= Config.MIN_INTERACTION_CONFIDENCE:
                    if not self._cooldown_ok((p.track_id, obj.track_id, action), ts):
                        continue
                    ev_img = (
                        emit_snapshot("interact", f"{p.track_id} {action.replace('_', ' ')} {obj.label}")
                        if persist_to_db
                        else None
                    )
                    if persist_to_db:
                        db.record_person_event(
                            user_id=self.user_id,
                            anonymous_person_track_id=p.track_id,
                            event_type=action,
                            associated_object_id=obj.db_object_id,
                            associated_object_name=obj.label,
                            location_zone=obj.current_zone,
                            confidence_score=score,
                            evidence_image=ev_img,
                            details=f"Pose-verified wrist/motion proximity near {obj.current_zone}",
                        )
                    emitted_events.append(
                        {
                            "category": "person",
                            "event_type": action,
                            "actor": p.track_id,
                            "object_name": obj.label,
                            "location": obj.current_zone,
                            "confidence_score": score,
                            "evidence_image": ev_img,
                            "timestamp": ts,
                        }
                    )

        return emitted_events
