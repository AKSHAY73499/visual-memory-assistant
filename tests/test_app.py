"""
tests/test_app.py
Automated tests for Visual Memory Assistant covering:
- Natural-language search query parsing & intent detection
- Image validation, webcam base64 decoding, and YOLO detection pipeline
- Flask authentication, user isolation, upload, search, history, and detail pages
"""

from __future__ import annotations

import base64
from datetime import datetime
import io
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import activity_analyzer
import app as app_module
from config import Config
import detector
import monitor as monitor_module
import qa_engine
import search_engine
from tracker import ByteStyleTracker
import zones as zones_module


class InMemoryDB:
    """Lightweight in-memory store mirroring database.py interfaces for isolated route testing."""

    def __init__(self) -> None:
        self.users: list[dict[str, Any]] = []
        self.memories: list[dict[str, Any]] = []
        self.objects: list[dict[str, Any]] = []
        self.zones: list[dict[str, Any]] = []
        self.object_states: list[dict[str, Any]] = []
        self.object_events: list[dict[str, Any]] = []
        self.person_events: list[dict[str, Any]] = []
        self.privacy: dict[int, dict[str, Any]] = {}
        self._user_seq = 1
        self._mem_seq = 1
        self._obj_seq = 1
        self._zone_seq = 1
        self._state_seq = 1
        self._oevt_seq = 1
        self._pevt_seq = 1

    def init_db(self) -> None:
        return None

    def check_db_health(self) -> tuple[bool, str]:
        return True, "InMemoryTestDB"

    def create_user(self, username: str, email: str, password_hash: str) -> int:
        uid = self._user_seq
        self._user_seq += 1
        self.users.append(
            {
                "id": uid,
                "username": username.strip(),
                "email": email.strip().lower(),
                "password": password_hash,
                "created_at": datetime.now(),
            }
        )
        return uid

    def get_user_by_email(self, email: str) -> dict[str, Any] | None:
        target = email.strip().lower()
        return next((u for u in self.users if u["email"] == target), None)

    def get_user_by_username(self, username: str) -> dict[str, Any] | None:
        target = username.strip()
        return next((u for u in self.users if u["username"] == target), None)

    def get_user_by_id(self, user_id: int) -> dict[str, Any] | None:
        u = next((u for u in self.users if u["id"] == user_id), None)
        if not u:
            return None
        return {k: v for k, v in u.items() if k != "password"}

    def save_memory(
        self,
        user_id: int,
        image_path: str,
        annotated_image_path: str | None,
        source_type: str,
        detections: list[dict[str, Any]],
    ) -> int:
        mid = self._mem_seq
        self._mem_seq += 1
        self.memories.append(
            {
                "id": mid,
                "user_id": user_id,
                "image_path": image_path,
                "annotated_image_path": annotated_image_path,
                "source_type": source_type,
                "upload_date": datetime.now(),
            }
        )
        for det in detections:
            oid = self._obj_seq
            self._obj_seq += 1
            bbox = det.get("bbox") or [None, None, None, None]
            self.objects.append(
                {
                    "id": oid,
                    "memory_id": mid,
                    "object_name": det["object_name"],
                    "confidence_score": float(det["confidence_score"]),
                    "bbox_x1": bbox[0],
                    "bbox_y1": bbox[1],
                    "bbox_x2": bbox[2],
                    "bbox_y2": bbox[3],
                }
            )
        return mid

    def _hydrate(self, mem: dict[str, Any]) -> dict[str, Any]:
        copy = dict(mem)
        copy["objects"] = [o for o in self.objects if o["memory_id"] == mem["id"]]
        return copy

    def get_user_memories(
        self, user_id: int, object_filter: str | None = None, limit: int | None = None
    ) -> list[dict[str, Any]]:
        mems = [self._hydrate(m) for m in self.memories if m["user_id"] == user_id]
        if object_filter:
            filt = object_filter.strip().lower()
            mems = [
                m for m in mems if any(filt in o["object_name"].lower() for o in m["objects"])
            ]
        mems.sort(key=lambda x: (x["upload_date"], x["id"]), reverse=True)
        return mems[:limit] if limit is not None else mems

    def get_memory_by_id(self, memory_id: int, user_id: int) -> dict[str, Any] | None:
        m = next(
            (m for m in self.memories if m["id"] == memory_id and m["user_id"] == user_id),
            None,
        )
        return self._hydrate(m) if m else None

    def delete_memory(self, memory_id: int, user_id: int) -> dict[str, Any] | None:
        m = next(
            (m for m in self.memories if m["id"] == memory_id and m["user_id"] == user_id),
            None,
        )
        if not m:
            return None
        self.memories = [x for x in self.memories if x["id"] != memory_id]
        self.objects = [o for o in self.objects if o["memory_id"] != memory_id]
        return m

    def replace_memory_detections(
        self, memory_id: int, user_id: int, detections: list[dict[str, Any]]
    ) -> bool:
        m = next(
            (m for m in self.memories if m["id"] == memory_id and m["user_id"] == user_id),
            None,
        )
        if not m:
            return False
        self.objects = [o for o in self.objects if o["memory_id"] != memory_id]
        for det in detections:
            oid = self._obj_seq
            self._obj_seq += 1
            bbox = det.get("bbox") or [None, None, None, None]
            self.objects.append(
                {
                    "id": oid,
                    "memory_id": memory_id,
                    "object_name": det["object_name"],
                    "confidence_score": float(det["confidence_score"]),
                    "bbox_x1": bbox[0],
                    "bbox_y1": bbox[1],
                    "bbox_x2": bbox[2],
                    "bbox_y2": bbox[3],
                }
            )
        return True

    def add_custom_object_tag(self, memory_id: int, user_id: int, object_name: str) -> bool:
        m = next(
            (m for m in self.memories if m["id"] == memory_id and m["user_id"] == user_id),
            None,
        )
        if not m:
            return False
        oid = self._obj_seq
        self._obj_seq += 1
        self.objects.append(
            {
                "id": oid,
                "memory_id": memory_id,
                "object_name": object_name.strip().lower(),
                "confidence_score": 1.0,
                "bbox_x1": None,
                "bbox_y1": None,
                "bbox_x2": None,
                "bbox_y2": None,
            }
        )
        return True

    def remove_object_tag(self, memory_id: int, object_id: int, user_id: int) -> bool:
        m = next(
            (m for m in self.memories if m["id"] == memory_id and m["user_id"] == user_id),
            None,
        )
        if not m:
            return False
        before = len(self.objects)
        self.objects = [
            o for o in self.objects if not (o["id"] == object_id and o["memory_id"] == memory_id)
        ]
        return len(self.objects) < before

    def get_user_zones(self, user_id: int) -> list[dict[str, Any]]:
        return [z for z in self.zones if z["user_id"] == user_id]

    def upsert_room_zone(
        self,
        user_id: int,
        zone_name: str,
        zone_type: str,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: str = "#38bdf8",
    ) -> int:
        for z in self.zones:
            if z["user_id"] == user_id and z["zone_name"].lower() == zone_name.strip().lower():
                z.update({"zone_type": zone_type, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "color": color})
                return z["id"]
        zid = self._zone_seq
        self._zone_seq += 1
        self.zones.append(
            {
                "id": zid,
                "user_id": user_id,
                "zone_name": zone_name.strip(),
                "zone_type": zone_type,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "color": color,
                "created_at": datetime.now(),
            }
        )
        return zid

    def delete_room_zone(self, zone_id: int, user_id: int) -> bool:
        before = len(self.zones)
        self.zones = [z for z in self.zones if not (z["id"] == zone_id and z["user_id"] == user_id)]
        return len(self.zones) < before

    def upsert_object_state(
        self,
        user_id: int,
        track_key: str,
        object_name: str,
        current_location: str,
        tracking_status: str,
        confidence_score: float,
        previous_location: str | None = None,
        last_evidence_image: str | None = None,
    ) -> int:
        for s in self.object_states:
            if s["user_id"] == user_id and s["track_key"] == track_key:
                s.update(
                    {
                        "object_name": object_name,
                        "current_location": current_location,
                        "previous_location": previous_location if previous_location is not None else s["previous_location"],
                        "tracking_status": tracking_status,
                        "confidence_score": confidence_score,
                        "last_seen_timestamp": datetime.now(),
                        "last_evidence_image": last_evidence_image or s["last_evidence_image"],
                    }
                )
                return s["object_id"]
        sid = self._state_seq
        self._state_seq += 1
        self.object_states.append(
            {
                "object_id": sid,
                "user_id": user_id,
                "track_key": track_key,
                "object_name": object_name,
                "current_location": current_location,
                "previous_location": previous_location,
                "last_seen_timestamp": datetime.now(),
                "tracking_status": tracking_status,
                "confidence_score": confidence_score,
                "last_evidence_image": last_evidence_image,
            }
        )
        return sid

    def get_object_states(self, user_id: int, limit: int = 50) -> list[dict[str, Any]]:
        return [s for s in self.object_states if s["user_id"] == user_id][:limit]

    def record_object_event(
        self,
        user_id: int,
        object_name: str,
        current_location: str,
        event_type: str,
        confidence_score: float,
        object_id: int | None = None,
        memory_id: int | None = None,
        previous_location: str | None = None,
        evidence_image: str | None = None,
        is_confirmed: bool = True,
    ) -> int:
        eid = self._oevt_seq
        self._oevt_seq += 1
        self.object_events.append(
            {
                "event_id": eid,
                "user_id": user_id,
                "object_id": object_id,
                "memory_id": memory_id,
                "object_name": object_name,
                "previous_location": previous_location,
                "current_location": current_location,
                "event_type": event_type,
                "timestamp": datetime.now(),
                "confidence_score": confidence_score,
                "evidence_image": evidence_image,
                "is_confirmed": is_confirmed,
            }
        )
        return eid

    def record_person_event(
        self,
        user_id: int,
        anonymous_person_track_id: str,
        event_type: str,
        associated_object_id: int | None = None,
        associated_object_name: str | None = None,
        location_zone: str | None = None,
        confidence_score: float = 0.0,
        evidence_image: str | None = None,
        details: str | None = None,
    ) -> int:
        eid = self._pevt_seq
        self._pevt_seq += 1
        self.person_events.append(
            {
                "event_id": eid,
                "user_id": user_id,
                "anonymous_person_track_id": anonymous_person_track_id,
                "event_type": event_type,
                "timestamp": datetime.now(),
                "associated_object_id": associated_object_id,
                "associated_object_name": associated_object_name,
                "location_zone": location_zone,
                "confidence_score": confidence_score,
                "evidence_image": evidence_image,
                "details": details,
            }
        )
        return eid

    def get_object_events(
        self, user_id: int, object_name: str | None = None, event_type: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        evts = [e for e in reversed(self.object_events) if e["user_id"] == user_id]
        if object_name:
            evts = [e for e in evts if object_name.lower() in e["object_name"].lower()]
        if event_type:
            evts = [e for e in evts if e["event_type"] == event_type]
        return evts[:limit]

    def get_person_events(self, user_id: int, limit: int = 50) -> list[dict[str, Any]]:
        return [p for p in reversed(self.person_events) if p["user_id"] == user_id][:limit]

    def get_activity_timeline(self, user_id: int, limit: int = 40) -> list[dict[str, Any]]:
        items = []
        for e in self.get_object_events(user_id, limit=limit):
            items.append(
                {
                    "category": "object",
                    "event_id": e["event_id"],
                    "title": f"{e['object_name'].title()} {e['event_type']}",
                    "event_type": e["event_type"],
                    "object_name": e["object_name"],
                    "previous_location": e["previous_location"],
                    "current_location": e["current_location"],
                    "timestamp": e["timestamp"],
                    "evidence_image": e["evidence_image"],
                }
            )
        return items[:limit]

    def delete_activity_event(self, category: str, event_id: int, user_id: int) -> str | None:
        return None

    def get_privacy_settings(self, user_id: int) -> dict[str, Any]:
        return self.privacy.setdefault(
            user_id,
            {
                "user_id": user_id,
                "monitoring_consent": 0,
                "consent_timestamp": None,
                "retention_days": 30,
                "blur_faces": 1,
            },
        )

    def update_privacy_settings(
        self, user_id: int, monitoring_consent: bool | None = None, retention_days: int | None = None, blur_faces: bool | None = None
    ) -> dict[str, Any]:
        cur = self.get_privacy_settings(user_id)
        if monitoring_consent is not None:
            cur["monitoring_consent"] = 1 if monitoring_consent else 0
            if monitoring_consent and not cur["consent_timestamp"]:
                cur["consent_timestamp"] = datetime.now()
        if retention_days is not None:
            cur["retention_days"] = int(retention_days)
        if blur_faces is not None:
            cur["blur_faces"] = 1 if blur_faces else 0
        return cur

    def purge_expired_events(self, user_id: int, retention_days: int) -> list[str]:
        return []

    def clear_user_activity_history(self, user_id: int) -> list[str]:
        self.object_events = [e for e in self.object_events if e["user_id"] != user_id]
        self.person_events = [p for p in self.person_events if p["user_id"] != user_id]
        self.object_states = [s for s in self.object_states if s["user_id"] != user_id]
        return []

    def query_object_qa(self, user_id: int, terms: list[str]) -> dict[str, Any]:
        low = [t.lower() for t in terms]
        states = [s for s in self.object_states if s["user_id"] == user_id and any(t in s["object_name"].lower() for t in low)]
        events = [e for e in reversed(self.object_events) if e["user_id"] == user_id and any(t in e["object_name"].lower() for t in low)]
        interactions = [
            p for p in reversed(self.person_events)
            if p["user_id"] == user_id and p.get("associated_object_name") and any(t in p["associated_object_name"].lower() for t in low)
        ]
        memories = self.search_memories_by_terms(user_id, terms)
        return {"states": states, "events": events, "interactions": interactions, "memories": memories}

    def query_events_by_time_window(self, user_id: int, target_hour: int, window_minutes: int = 45) -> dict[str, Any]:
        return {"object_events": self.get_object_events(user_id), "person_events": self.get_person_events(user_id)}

    def query_moved_today(self, user_id: int) -> list[dict[str, Any]]:
        return [e for e in reversed(self.object_events) if e["user_id"] == user_id and e["event_type"] == "moved"]

    def get_dashboard_stats(self, user_id: int) -> dict[str, Any]:
        mems = self.get_user_memories(user_id)
        all_objs = [o for m in mems for o in m["objects"]]
        unique_names = {o["object_name"] for o in all_objs}
        recent_objects = []
        for m in mems:
            for o in m["objects"]:
                recent_objects.append(
                    {
                        "object_name": o["object_name"],
                        "confidence_score": o["confidence_score"],
                        "memory_id": m["id"],
                        "upload_date": m["upload_date"],
                    }
                )
        counts: dict[str, int] = {}
        for o in all_objs:
            counts[o["object_name"]] = counts.get(o["object_name"], 0) + 1
        top_objects = [
            {"object_name": k, "occurrence_count": v, "last_seen": datetime.now()}
            for k, v in sorted(counts.items(), key=lambda kv: kv[1], reverse=True)
        ]
        return {
            "total_memories": len(mems),
            "total_objects": len(all_objs),
            "unique_objects": len(unique_names),
            "recent_memories": mems[:6],
            "recent_objects": recent_objects[:12],
            "top_objects": top_objects[:8],
        }

    def search_memories_by_terms(self, user_id: int, terms: list[str]) -> list[dict[str, Any]]:
        lowered = [t.lower() for t in terms]
        matched = []
        for m in self.get_user_memories(user_id):
            if any(
                any(term in o["object_name"].lower() for term in lowered)
                for o in m["objects"]
            ):
                matched.append(m)
        return matched


@pytest.fixture()
def isolated_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Configure an isolated Flask test app with temporary storage and in-memory DB."""
    fake_db = InMemoryDB()

    static_dir = tmp_path / "static"
    upload_dir = static_dir / "uploads"
    annotated_dir = static_dir / "annotated"
    event_dir = static_dir / "events"
    upload_dir.mkdir(parents=True)
    annotated_dir.mkdir(parents=True)
    event_dir.mkdir(parents=True)

    monkeypatch.setattr(Config, "STATIC_DIR", static_dir)
    monkeypatch.setattr(Config, "UPLOAD_FOLDER", upload_dir)
    monkeypatch.setattr(Config, "ANNOTATED_FOLDER", annotated_dir)
    monkeypatch.setattr(Config, "EVENT_FOLDER", event_dir)
    monkeypatch.setattr(app_module, "db", fake_db)
    monkeypatch.setattr(activity_analyzer, "db", fake_db)
    monkeypatch.setattr(monitor_module, "db", fake_db)
    monkeypatch.setattr(qa_engine, "db", fake_db)
    monkeypatch.setattr(search_engine, "search_memories_by_terms", fake_db.search_memories_by_terms)

    def fake_detect(image_path: Path):
        ann_path = annotated_dir / f"ann_{image_path.name}"
        ann_path.write_bytes(image_path.read_bytes())
        return (
            [
                {"object_name": "cell phone", "confidence_score": 0.94, "bbox": [10, 10, 80, 120]},
                {"object_name": "bottle", "confidence_score": 0.88, "bbox": [90, 20, 140, 160]},
            ],
            ann_path,
        )

    monkeypatch.setattr(app_module, "detect_objects_and_annotate", fake_detect)

    flask_app = app_module.create_app(init_database=False)
    flask_app.config["TESTING"] = True
    return flask_app, fake_db


def _make_jpeg_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (200, 200), color=(40, 120, 200)).save(buf, format="JPEG")
    return buf.getvalue()


def test_search_query_parsing():
    q1 = search_engine.parse_search_query("When did I last see my bottle?")
    assert q1["intent"] == "last_seen"
    assert "bottle" in q1["search_terms"]

    q2 = search_engine.parse_search_query("Find images containing a mobile phone.")
    assert q2["intent"] == "search"
    assert "cell phone" in q2["search_terms"]

    q3 = search_engine.parse_search_query("Show my laptop images.")
    assert "laptop" in q3["search_terms"]

    q4 = search_engine.parse_search_query("Find my keys.")
    assert "key" in q4["search_terms"]


def test_webcam_capture_and_invalid_upload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(Config, "UPLOAD_FOLDER", tmp_path / "uploads")
    raw = _make_jpeg_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    saved = detector.save_webcam_capture(f"data:image/jpeg;base64,{b64}", user_id=7)
    assert saved.exists()
    assert saved.name.startswith("u7_cam_")

    with pytest.raises(ValueError):
        detector.save_webcam_capture("not-a-valid-payload", user_id=7)


def test_end_to_end_auth_upload_search_and_isolation(isolated_app):
    flask_app, _ = isolated_app
    client_a = flask_app.test_client()
    client_b = flask_app.test_client()

    # 1. Register User A
    res = client_a.post(
        "/register",
        data={
            "username": "alice",
            "email": "alice@example.com",
            "password": "password123",
            "confirm_password": "password123",
        },
        follow_redirects=True,
    )
    assert res.status_code == 200
    assert b"Activity Dashboard" in res.data

    # 2. Upload an image as User A
    img_bytes = _make_jpeg_bytes()
    res = client_a.post(
        "/upload",
        data={"image_file": (io.BytesIO(img_bytes), "desk.jpg")},
        content_type="multipart/form-data",
        follow_redirects=True,
    )
    assert res.status_code == 200
    assert b"cell phone" in res.data
    assert b"bottle" in res.data

    # 3. Upload via webcam payload as User A
    b64 = base64.b64encode(img_bytes).decode("ascii")
    res = client_a.post(
        "/upload",
        data={"webcam_image": f"data:image/jpeg;base64,{b64}"},
        follow_redirects=True,
    )
    assert res.status_code == 200
    assert b"Webcam" in res.data

    # 4. Smart Search as User A
    res = client_a.get("/search?q=When+did+I+last+see+my+bottle%3F")
    assert res.status_code == 200
    assert b"You last saw" in res.data

    res = client_a.get("/search?q=Find+images+containing+a+mobile+phone.")
    assert res.status_code == 200
    assert b"Found 2 memories" in res.data
    assert b"/memory/1/highlight" in res.data
    assert b"cell phone 94%" in res.data
    assert b"bottle 88%" not in res.data

    res_hl = client_a.get("/memory/1/highlight?q=bottle")
    assert res_hl.status_code == 200
    assert res_hl.mimetype == "image/jpeg"
    assert res_hl.data[:2] == b"\xff\xd8"

    # 5. History & Dashboard
    res = client_a.get("/dashboard")
    assert res.status_code == 200
    assert b"Photo Memories" in res.data

    res = client_a.get("/history")
    assert res.status_code == 200
    assert b"Memory #1" in res.data

    # 6. User B isolation check (cannot see User A's memory #1)
    client_b.post(
        "/register",
        data={
            "username": "bob",
            "email": "bob@example.com",
            "password": "password123",
            "confirm_password": "password123",
        },
        follow_redirects=True,
    )
    res_b = client_b.get("/memory/1", follow_redirects=True)
    assert b"Memory not found" in res_b.data

    # 7. Add custom object tag & re-analyze on Memory #1 as User A
    res_add = client_a.post(
        "/memory/1/add_object",
        data={"object_name": "sticky note"},
        follow_redirects=True,
    )
    assert res_add.status_code == 200
    assert b"sticky note" in res_add.data

    res_re = client_a.post("/memory/1/reanalyze", follow_redirects=True)
    assert res_re.status_code == 200
    assert b"Re-analysis complete!" in res_re.data

    # 8. Delete Memory #1 as User A
    res_del = client_a.post("/memory/1/delete", follow_redirects=True)
    assert res_del.status_code == 200
    assert b"Visual memory deleted." in res_del.data


def test_cross_model_detection_merge():
    raw = [
        {"object_name": "scissors", "confidence_score": 0.66, "bbox": [235, 105, 354, 207], "source_model": "coco"},
        {"object_name": "glasses", "confidence_score": 0.41, "bbox": [236, 104, 354, 207], "source_model": "world"},
        {"object_name": "camera", "confidence_score": 0.88, "bbox": [369, 135, 527, 270], "source_model": "oiv7"},
        {"object_name": "cell phone", "confidence_score": 0.54, "bbox": [368, 137, 526, 271], "source_model": "coco"},
        {"object_name": "book", "confidence_score": 0.50, "bbox": [502, 56, 645, 223], "source_model": "coco"},
        {"object_name": "book", "confidence_score": 0.28, "bbox": [501, 56, 645, 222], "source_model": "world"},
        {"object_name": "mobile phone", "confidence_score": 0.33, "bbox": [502, 54, 646, 223], "source_model": "oiv7"},
    ]
    merged = detector._merge_detections(raw)
    names = [m["object_name"] for m in merged]
    assert "glasses" in names
    assert "scissors" not in names
    assert "camera" in names
    assert "cell phone" not in names
    assert "book" in names
    assert "mobile phone" not in names


def test_zone_mapping():
    zones = [
        {"zone_name": "Table", "x1": 0.05, "y1": 0.40, "x2": 0.45, "y2": 0.90},
        {"zone_name": "Couch", "x1": 0.55, "y1": 0.35, "x2": 0.95, "y2": 0.90},
    ]
    assert zones_module.map_bbox_to_zone([120, 480, 200, 560], 1000, 1000, zones) == "Table"
    assert zones_module.map_bbox_to_zone([650, 420, 760, 520], 1000, 1000, zones) == "Couch"
    assert zones_module.map_bbox_to_zone([460, 20, 520, 90], 1000, 1000, zones) == "Unmapped Area"


def test_tracker_and_temporal_movement_stabilization(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fake_db = InMemoryDB()
    monkeypatch.setattr(activity_analyzer, "db", fake_db)
    monkeypatch.setattr(Config, "EVENT_FOLDER", tmp_path / "events")
    monkeypatch.setattr(Config, "STATIC_DIR", tmp_path)
    monkeypatch.setattr(Config, "STABILITY_FRAMES", 3)

    tracker = ByteStyleTracker(max_missed_person=3, max_missed_object=3)
    analyzer = activity_analyzer.ActivityAnalyzer(user_id=1, blur_faces=False)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    zones = [
        {"zone_name": "Table", "x1": 0.05, "y1": 0.40, "x2": 0.45, "y2": 0.90, "color": "#38bdf8"},
        {"zone_name": "Couch", "x1": 0.55, "y1": 0.40, "x2": 0.95, "y2": 0.90, "color": "#34d399"},
    ]

    # 2 frames on Table -> object appears
    for _ in range(2):
        step = tracker.update([], [], [{"object_name": "keys", "confidence_score": 0.72, "bbox": [100, 260, 150, 310]}], ["Table"], 640, 480)
        analyzer.process_step(frame, zones, step, [], list(tracker.object_tracks.values()), persist_to_db=True)

    assert len(fake_db.object_events) == 1
    assert fake_db.object_events[0]["event_type"] == "appeared"

    # 1 brief flicker frame to Couch -> must NOT emit moved yet
    step = tracker.update([], [], [{"object_name": "keys", "confidence_score": 0.68, "bbox": [420, 260, 470, 310]}], ["Couch"], 640, 480)
    analyzer.process_step(frame, zones, step, [], list(tracker.object_tracks.values()), persist_to_db=True)
    assert not any(e["event_type"] == "moved" for e in fake_db.object_events)

    # 2 more confirmed frames on Couch (total 3 consecutive) -> emits moved
    for _ in range(2):
        step = tracker.update([], [], [{"object_name": "keys", "confidence_score": 0.75, "bbox": [420, 260, 470, 310]}], ["Couch"], 640, 480)
        analyzer.process_step(frame, zones, step, [], list(tracker.object_tracks.values()), persist_to_db=True)

    moved = [e for e in fake_db.object_events if e["event_type"] == "moved"]
    assert len(moved) == 1
    assert moved[0]["previous_location"] == "Table"
    assert moved[0]["current_location"] == "Couch"


def test_pose_interaction_evidence_and_qa(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fake_db = InMemoryDB()
    monkeypatch.setattr(qa_engine, "db", fake_db)
    monkeypatch.setattr(search_engine, "search_memories_by_terms", fake_db.search_memories_by_terms)

    analyzer = activity_analyzer.ActivityAnalyzer(user_id=1)
    # Build 17 keypoints with left wrist (idx 9) directly on the object bbox
    kps_near = [[0.0, 0.0, 0.0] for _ in range(17)]
    kps_near[9] = [130.0, 200.0, 0.92]
    person_near = activity_analyzer.TrackState(
        track_id="Person-1", label="person", bbox=[80, 60, 220, 360], confidence=0.9, is_person=True, keypoints=kps_near
    )
    obj = activity_analyzer.TrackState(
        track_id="bag#1", label="bag", bbox=[115, 185, 165, 240], confidence=0.85, current_zone="Table"
    )
    score, action = analyzer._evaluate_person_object_evidence(person_near, obj)
    assert score >= Config.MIN_INTERACTION_CONFIDENCE
    assert action == "interacting"

    # Distant person with no wrist proximity must NOT be attributed
    kps_far = [[0.0, 0.0, 0.0] for _ in range(17)]
    kps_far[9] = [520.0, 180.0, 0.90]
    person_far = activity_analyzer.TrackState(
        track_id="Person-2", label="person", bbox=[460, 60, 600, 360], confidence=0.9, is_person=True, keypoints=kps_far
    )
    score_far, action_far = analyzer._evaluate_person_object_evidence(person_far, obj)
    assert score_far < Config.MIN_INTERACTION_CONFIDENCE
    assert action_far is None

    # Populate DB for QA verification
    oid = fake_db.upsert_object_state(1, "keys#1", "keys", "Couch", "active", 0.88, previous_location="Table")
    fake_db.record_object_event(1, "keys", "Couch", "moved", 0.88, object_id=oid, previous_location="Table")
    fake_db.record_person_event(1, "Person-1", "entered_room", location_zone="Door", confidence_score=0.91)
    fake_db.record_person_event(1, "Person-1", "picking_up", associated_object_id=oid, associated_object_name="keys", location_zone="Table", confidence_score=0.84)

    ans_keys = qa_engine.answer_question(1, "Where did I keep my keys?")
    assert "Couch" in ans_keys["answer"]
    assert "Table" in ans_keys["answer"]

    ans_who = qa_engine.answer_question(1, "Who entered the room?")
    assert "Person-1" in ans_who["answer"]

    ans_today = qa_engine.answer_question(1, "What objects were moved today?")
    assert "Keys moved from Table to Couch" in ans_today["answer"]

    ans_missing = qa_engine.answer_question(1, "Where is my passport?")
    assert "could not determine" in ans_missing["answer"].lower()


def test_monitor_consent_zones_activity_and_qa_routes(isolated_app, monkeypatch: pytest.MonkeyPatch):
    flask_app, fake_db = isolated_app
    client = flask_app.test_client()

    client.post(
        "/register",
        data={
            "username": "maya",
            "email": "maya@example.com",
            "password": "password123",
            "confirm_password": "password123",
        },
        follow_redirects=True,
    )

    # Monitoring blocked without consent
    res_blocked = client.post("/api/monitor/start", json={"mode": "browser"})
    assert res_blocked.status_code == 403

    # Grant consent & start
    res_start = client.post("/api/monitor/start", json={"mode": "browser", "consent_accepted": True})
    assert res_start.status_code == 200
    assert res_start.get_json()["state"]["active"] is True

    # Zone CRUD
    res_zone = client.post(
        "/api/zones",
        json={"zone_name": "Table", "zone_type": "surface", "x1": 0.1, "y1": 0.3, "x2": 0.5, "y2": 0.8, "color": "#38bdf8"},
    )
    assert res_zone.status_code == 200
    assert len(res_zone.get_json()["zones"]) == 1

    # Mock fast frame detection to test /api/monitor/frame end-to-end
    monkeypatch.setattr(detector, "detect_pose_people", lambda frame, imgsz=640, conf=0.30: [])
    monkeypatch.setattr(
        detector,
        "detect_frame_objects",
        lambda frame, high_recall=False, imgsz=None: [
            {"object_name": "wallet", "confidence_score": 0.82, "bbox": [120, 200, 180, 250]}
        ],
    )
    b64 = base64.b64encode(_make_jpeg_bytes()).decode("ascii")
    res_frame = client.post("/api/monitor/frame", json={"frame": f"data:image/jpeg;base64,{b64}"})
    assert res_frame.status_code == 200
    assert res_frame.get_json()["state"]["frames_processed"] == 1

    client.post("/api/monitor/stop")

    for path in ("/monitor", "/zones", "/activity", "/qa", "/dashboard"):
        r = client.get(path)
        assert r.status_code == 200

    res_qa = client.post("/api/qa", json={"question": "Where is my wallet?"})
    assert res_qa.status_code == 200
