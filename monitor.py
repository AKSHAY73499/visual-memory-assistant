"""
monitor.py
Real-time webcam monitoring engine for Visual Memory Assistant.
Features scene-change & motion gating to minimize CPU load, tiered YOLO +
YOLO-Pose execution, ByteTrack-style tracking, room zone mapping, and
optional local OpenCV camera capture with graceful error handling.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from datetime import datetime
import threading
import time
from typing import Any

import cv2
import numpy as np

from activity_analyzer import ActivityAnalyzer, render_evidence_frame
from config import Config
import database as db
import detector
from tracker import ByteStyleTracker
from zones import map_bbox_to_zone


def compute_scene_change(prev_gray: np.ndarray | None, frame_bgr: np.ndarray) -> tuple[float, np.ndarray]:
    """
    Lightweight OpenCV motion/scene-change estimator.
    Normalizes global illumination shifts before computing pixel difference ratio
    so minor lighting fluctuations do not trigger false detections.
    """
    small = cv2.resize(frame_bgr, (320, 180))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    if prev_gray is None:
        return 1.0, gray

    # Compensate uniform global brightness drift
    mean_diff = float(np.mean(gray)) - float(np.mean(prev_gray))
    adjusted = np.clip(gray.astype(np.float32) - mean_diff, 0, 255).astype(np.uint8)
    diff = cv2.absdiff(prev_gray, adjusted)
    _, thresh = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)
    motion_ratio = float(np.count_nonzero(thresh)) / float(thresh.size)
    return motion_ratio, gray


@dataclass
class MonitorSession:
    """Holds per-user monitoring state, tracker, analyzer, and live telemetry."""

    user_id: int
    active: bool = False
    mode: str = "browser"  # browser | server_camera
    blur_faces: bool = True
    started_at: datetime | None = None
    frames_processed: int = 0
    frames_skipped_idle: int = 0
    last_motion_ratio: float = 0.0
    last_high_recall_at: float = 0.0
    last_person_seen_at: float = 0.0
    frame_width: int = 640
    frame_height: int = 480
    prev_gray: np.ndarray | None = None
    tracker: ByteStyleTracker = field(default_factory=ByteStyleTracker)
    analyzer: ActivityAnalyzer = field(init=False)
    recent_events: list[dict[str, Any]] = field(default_factory=list)
    latest_snapshot_b64: str | None = None
    last_error: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    _stop_event: threading.Event = field(default_factory=threading.Event)
    _cam_thread: threading.Thread | None = None

    def __post_init__(self) -> None:
        self.analyzer = ActivityAnalyzer(user_id=self.user_id, blur_faces=self.blur_faces)

    def reset_for_start(self, mode: str, blur_faces: bool) -> None:
        self.active = True
        self.mode = mode
        self.blur_faces = blur_faces
        self.started_at = datetime.now()
        self.frames_processed = 0
        self.frames_skipped_idle = 0
        self.last_motion_ratio = 0.0
        self.last_high_recall_at = 0.0
        self.prev_gray = None
        self.tracker = ByteStyleTracker(
            max_missed_person=Config.MISSING_FRAMES,
            max_missed_object=Config.MISSING_FRAMES + 2,
        )
        self.analyzer = ActivityAnalyzer(user_id=self.user_id, blur_faces=blur_faces)
        self.last_error = None
        self._stop_event.clear()

    def stop(self) -> None:
        self.active = False
        self._stop_event.set()
        if self._cam_thread and self._cam_thread.is_alive():
            self._cam_thread.join(timeout=2.0)
        self._cam_thread = None

    def process_bgr_frame(self, frame_bgr: np.ndarray, force_high_recall: bool = False) -> dict[str, Any]:
        """Run scene gating, tiered YOLO + Pose detection, tracking, zones, and activity analysis."""
        with self.lock:
            if not self.active:
                return {"active": False, "message": "Monitoring is stopped."}

            now_ts = time.time()
            now_dt = datetime.now()
            h, w = frame_bgr.shape[:2]
            self.frame_width = int(w)
            self.frame_height = int(h)

            zones = db.get_user_zones(self.user_id)
            motion_ratio, self.prev_gray = compute_scene_change(self.prev_gray, frame_bgr)
            self.last_motion_ratio = round(motion_ratio, 4)

            time_since_high_recall = now_ts - self.last_high_recall_at
            is_first = self.frames_processed == 0
            # Skip heavy YOLO inference when room is completely static & scanned recently
            if (
                not is_first
                and not force_high_recall
                and motion_ratio < 0.015
                and time_since_high_recall < 8.0
                and not any(p.status == "active" for p in self.tracker.person_tracks.values())
            ):
                self.frames_skipped_idle += 1
                return self.snapshot_state(zones, skipped_idle=True)

            # Deep 3-model + CLIP pass only on first frame, explicit deep scan, or every 15s when settled
            run_high_recall = (
                is_first
                or force_high_recall
                or (time_since_high_recall >= 15.0 and motion_ratio < 0.04)
            )
            if run_high_recall:
                self.last_high_recall_at = now_ts

            person_dets = detector.detect_pose_people(frame_bgr, imgsz=480, conf=0.30)
            object_dets = detector.detect_frame_objects(frame_bgr, high_recall=run_high_recall)

            person_zones = [map_bbox_to_zone(d["bbox"], w, h, zones) for d in person_dets]
            object_zones = [map_bbox_to_zone(d["bbox"], w, h, zones) for d in object_dets]

            step = self.tracker.update(
                person_detections=person_dets,
                person_zones=person_zones,
                object_detections=object_dets,
                object_zones=object_zones,
                frame_width=w,
                frame_height=h,
                age_objects=run_high_recall or motion_ratio >= 0.015,
                now=now_dt,
            )

            all_people = list(self.tracker.person_tracks.values())
            all_objects = list(self.tracker.object_tracks.values())

            emitted = self.analyzer.process_step(
                frame=frame_bgr,
                zones=zones,
                tracker_step=step,
                all_people=all_people,
                all_objects=all_objects,
                persist_to_db=True,
                now=now_dt,
            )

            self.frames_processed += 1
            if emitted:
                self.recent_events = (emitted + self.recent_events)[:15]

            # In browser mode, client renders smooth 30fps <video> + canvas overlay directly,
            # avoiding costly JPEG encode + base64 transfer on every frame.
            if self.mode == "server_camera":
                annotated = render_evidence_frame(
                    frame_bgr,
                    zones,
                    all_people,
                    all_objects,
                    blur_faces=self.blur_faces,
                )
                ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
                if ok:
                    self.latest_snapshot_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
            else:
                self.latest_snapshot_b64 = None

            return self.snapshot_state(
                zones,
                skipped_idle=False,
                high_recall=run_high_recall,
                new_events=emitted,
            )

    def snapshot_state(
        self,
        zones: list[dict[str, Any]] | None = None,
        skipped_idle: bool = False,
        high_recall: bool = False,
        new_events: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Serialize live tracking state for dashboard polling."""
        active_people = [
            {
                "track_id": p.track_id,
                "zone": p.current_zone,
                "confidence": round(p.confidence, 3),
                "status": p.status,
                "bbox": p.bbox,
                "keypoints": p.keypoints,
            }
            for p in self.tracker.person_tracks.values()
            if p.status != "missing"
        ]
        tracked_objects = [
            {
                "track_id": o.track_id,
                "object_name": o.label,
                "zone": o.current_zone,
                "stable_zone": o.stable_zone,
                "status": o.status,
                "confidence": round(o.confidence, 3),
                "bbox": o.bbox,
                "last_seen": o.last_seen.strftime("%I:%M:%S %p"),
            }
            for o in self.tracker.object_tracks.values()
        ]

        serialized_zones = [
            {
                "zone_name": z["zone_name"],
                "x1": z["x1"],
                "y1": z["y1"],
                "x2": z["x2"],
                "y2": z["y2"],
                "color": z.get("color", "#38bdf8"),
            }
            for z in (zones or [])
        ]

        serialized_events = [
            {
                **ev,
                "timestamp": ev["timestamp"].strftime("%I:%M:%S %p")
                if isinstance(ev.get("timestamp"), datetime)
                else str(ev.get("timestamp", "")),
            }
            for ev in (new_events if new_events is not None else self.recent_events)
        ]

        return {
            "active": self.active,
            "mode": self.mode,
            "blur_faces": self.blur_faces,
            "frame_width": self.frame_width,
            "frame_height": self.frame_height,
            "frames_processed": self.frames_processed,
            "frames_skipped_idle": self.frames_skipped_idle,
            "skipped_idle": skipped_idle,
            "high_recall_pass": high_recall,
            "motion_ratio": self.last_motion_ratio,
            "people": active_people,
            "objects": tracked_objects,
            "zones": serialized_zones,
            "zones_count": len(serialized_zones),
            "recent_events": serialized_events,
            "annotated_frame": self.latest_snapshot_b64,
            "last_error": self.last_error,
        }


class MonitoringManager:
    """Global registry managing MonitorSession instances per user_id."""

    def __init__(self) -> None:
        self._sessions: dict[int, MonitorSession] = {}
        self._lock = threading.Lock()

    def get_session(self, user_id: int) -> MonitorSession:
        with self._lock:
            session = self._sessions.get(user_id)
            if session is None:
                session = MonitorSession(user_id=user_id)
                self._sessions[user_id] = session
            return session

    def start(self, user_id: int, mode: str = "browser", blur_faces: bool = True, camera_index: int = 0) -> dict[str, Any]:
        session = self.get_session(user_id)
        session.stop()
        session.reset_for_start(mode=mode, blur_faces=blur_faces)

        if mode == "server_camera":
            thread = threading.Thread(
                target=self._server_camera_loop,
                args=(session, camera_index),
                daemon=True,
            )
            session._cam_thread = thread
            thread.start()

        return session.snapshot_state()

    def stop(self, user_id: int) -> dict[str, Any]:
        session = self.get_session(user_id)
        session.stop()
        return session.snapshot_state()

    def process_data_url(self, user_id: int, data_url: str, force_high_recall: bool = False) -> dict[str, Any]:
        session = self.get_session(user_id)
        if not session.active:
            raise ValueError("Monitoring session is not active. Click Start Monitoring first.")
        if not data_url or "," not in data_url:
            raise ValueError("Invalid webcam frame payload.")

        _, encoded = data_url.split(",", 1)
        raw = base64.b64decode(encoded)
        arr = np.frombuffer(raw, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("Could not decode webcam frame.")

        return session.process_bgr_frame(frame, force_high_recall=force_high_recall)

    def _server_camera_loop(self, session: MonitorSession, camera_index: int) -> None:
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            session.last_error = f"Could not open local camera #{camera_index}. Switch to Browser Camera mode."
            session.active = False
            return

        interval = max(0.3, Config.MONITOR_INTERVAL_MS / 1000.0)
        try:
            while not session._stop_event.is_set() and session.active:
                ok, frame = cap.read()
                if not ok or frame is None:
                    session.last_error = "Camera disconnected or frame read failed."
                    session.active = False
                    break
                try:
                    session.process_bgr_frame(frame)
                except Exception as exc:
                    session.last_error = f"Processing error: {exc}"
                time.sleep(interval)
        finally:
            cap.release()


monitoring_manager = MonitoringManager()
