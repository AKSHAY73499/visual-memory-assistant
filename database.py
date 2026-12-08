"""
database.py
MySQL database connection management, schema initialization,
and parameterized query helpers for Visual Memory Assistant.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Generator

import pymysql
from pymysql.cursors import DictCursor

from config import Config

DatabaseError = pymysql.MySQLError


def get_connection(include_db: bool = True):
    """Create and return a MySQL connection using configured credentials."""
    kwargs: dict[str, Any] = {
        "host": Config.MYSQL_HOST,
        "port": Config.MYSQL_PORT,
        "user": Config.MYSQL_USER,
        "password": Config.MYSQL_PASSWORD,
        "charset": "utf8mb4",
        "connect_timeout": 3,
        "autocommit": False,
    }
    if include_db:
        kwargs["database"] = Config.MYSQL_DATABASE
    return pymysql.connect(**kwargs)


@contextmanager
def db_cursor(dictionary: bool = True, commit: bool = False) -> Generator[Any, None, None]:
    """Context manager yielding a MySQL cursor and safely closing resources."""
    conn = get_connection(include_db=True)
    cursor_cls = DictCursor if dictionary else pymysql.cursors.Cursor
    cursor = conn.cursor(cursor_cls)
    try:
        yield cursor
        if commit:
            conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        cursor.close()
        conn.close()


def init_db() -> None:
    """Create the MySQL database and required tables if they do not exist."""
    conn = get_connection(include_db=False)
    cursor = conn.cursor()
    try:
        cursor.execute(
            f"CREATE DATABASE IF NOT EXISTS `{Config.MYSQL_DATABASE}` "
            "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
        )
        cursor.execute(f"USE `{Config.MYSQL_DATABASE}`")

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INT AUTO_INCREMENT PRIMARY KEY,
                username VARCHAR(80) NOT NULL UNIQUE,
                email VARCHAR(120) NOT NULL UNIQUE,
                password VARCHAR(255) NOT NULL,
                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
            ) ENGINE=InnoDB
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS memories (
                id INT AUTO_INCREMENT PRIMARY KEY,
                user_id INT NOT NULL,
                image_path VARCHAR(255) NOT NULL,
                annotated_image_path VARCHAR(255) NULL,
                source_type VARCHAR(20) NOT NULL DEFAULT 'upload',
                upload_date DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                CONSTRAINT fk_memories_user
                    FOREIGN KEY (user_id) REFERENCES users(id)
                    ON DELETE CASCADE,
                INDEX idx_memories_user_date (user_id, upload_date)
            ) ENGINE=InnoDB
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS detected_objects (
                id INT AUTO_INCREMENT PRIMARY KEY,
                memory_id INT NOT NULL,
                object_name VARCHAR(100) NOT NULL,
                confidence_score FLOAT NOT NULL,
                bbox_x1 INT NULL,
                bbox_y1 INT NULL,
                bbox_x2 INT NULL,
                bbox_y2 INT NULL,
                CONSTRAINT fk_objects_memory
                    FOREIGN KEY (memory_id) REFERENCES memories(id)
                    ON DELETE CASCADE,
                INDEX idx_objects_memory (memory_id),
                INDEX idx_objects_name (object_name)
            ) ENGINE=InnoDB
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS room_zones (
                id INT AUTO_INCREMENT PRIMARY KEY,
                user_id INT NOT NULL,
                zone_name VARCHAR(80) NOT NULL,
                zone_type VARCHAR(40) NOT NULL DEFAULT 'general',
                x1 FLOAT NOT NULL,
                y1 FLOAT NOT NULL,
                x2 FLOAT NOT NULL,
                y2 FLOAT NOT NULL,
                color VARCHAR(20) NOT NULL DEFAULT '#38bdf8',
                created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                CONSTRAINT fk_zones_user
                    FOREIGN KEY (user_id) REFERENCES users(id)
                    ON DELETE CASCADE,
                UNIQUE KEY uq_user_zone_name (user_id, zone_name),
                INDEX idx_zones_user (user_id)
            ) ENGINE=InnoDB
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS object_current_state (
                object_id INT AUTO_INCREMENT PRIMARY KEY,
                user_id INT NOT NULL,
                track_key VARCHAR(80) NOT NULL,
                object_name VARCHAR(100) NOT NULL,
                current_location VARCHAR(100) NOT NULL,
                previous_location VARCHAR(100) NULL,
                last_seen_timestamp DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                tracking_status VARCHAR(30) NOT NULL DEFAULT 'active',
                confidence_score FLOAT NOT NULL DEFAULT 0.0,
                last_evidence_image VARCHAR(255) NULL,
                CONSTRAINT fk_objstate_user
                    FOREIGN KEY (user_id) REFERENCES users(id)
                    ON DELETE CASCADE,
                UNIQUE KEY uq_user_track_key (user_id, track_key),
                INDEX idx_objstate_user_name (user_id, object_name),
                INDEX idx_objstate_last_seen (user_id, last_seen_timestamp)
            ) ENGINE=InnoDB
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS object_events (
                event_id INT AUTO_INCREMENT PRIMARY KEY,
                user_id INT NOT NULL,
                object_id INT NULL,
                memory_id INT NULL,
                object_name VARCHAR(100) NOT NULL,
                previous_location VARCHAR(100) NULL,
                current_location VARCHAR(100) NOT NULL,
                event_type VARCHAR(40) NOT NULL,
                timestamp DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                confidence_score FLOAT NOT NULL,
                evidence_image VARCHAR(255) NULL,
                is_confirmed TINYINT(1) NOT NULL DEFAULT 1,
                CONSTRAINT fk_objevt_user
                    FOREIGN KEY (user_id) REFERENCES users(id)
                    ON DELETE CASCADE,
                CONSTRAINT fk_objevt_object
                    FOREIGN KEY (object_id) REFERENCES object_current_state(object_id)
                    ON DELETE SET NULL,
                CONSTRAINT fk_objevt_memory
                    FOREIGN KEY (memory_id) REFERENCES memories(id)
                    ON DELETE SET NULL,
                INDEX idx_objevt_user_time (user_id, timestamp),
                INDEX idx_objevt_user_name (user_id, object_name),
                INDEX idx_objevt_type (event_type)
            ) ENGINE=InnoDB
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS person_events (
                event_id INT AUTO_INCREMENT PRIMARY KEY,
                user_id INT NOT NULL,
                anonymous_person_track_id VARCHAR(40) NOT NULL,
                event_type VARCHAR(40) NOT NULL,
                timestamp DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                associated_object_id INT NULL,
                associated_object_name VARCHAR(100) NULL,
                location_zone VARCHAR(100) NULL,
                confidence_score FLOAT NOT NULL DEFAULT 0.0,
                evidence_image VARCHAR(255) NULL,
                details VARCHAR(255) NULL,
                CONSTRAINT fk_personevt_user
                    FOREIGN KEY (user_id) REFERENCES users(id)
                    ON DELETE CASCADE,
                CONSTRAINT fk_personevt_object
                    FOREIGN KEY (associated_object_id) REFERENCES object_current_state(object_id)
                    ON DELETE SET NULL,
                INDEX idx_personevt_user_time (user_id, timestamp),
                INDEX idx_personevt_track (user_id, anonymous_person_track_id)
            ) ENGINE=InnoDB
            """
        )

        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS user_privacy_settings (
                user_id INT PRIMARY KEY,
                monitoring_consent TINYINT(1) NOT NULL DEFAULT 0,
                consent_timestamp DATETIME NULL,
                retention_days INT NOT NULL DEFAULT 30,
                blur_faces TINYINT(1) NOT NULL DEFAULT 1,
                CONSTRAINT fk_privacy_user
                    FOREIGN KEY (user_id) REFERENCES users(id)
                    ON DELETE CASCADE
            ) ENGINE=InnoDB
            """
        )
        conn.commit()
    finally:
        cursor.close()
        conn.close()


def check_db_health() -> tuple[bool, str]:
    """Verify MySQL connectivity and table availability."""
    try:
        with db_cursor() as cursor:
            cursor.execute("SELECT 1")
            cursor.fetchone()
        return True, "Connected"
    except DatabaseError as exc:
        return False, str(exc)


# ---------------------------------------------------------------------------
# User Queries
# ---------------------------------------------------------------------------

def create_user(username: str, email: str, password_hash: str) -> int:
    """Insert a new user and return the generated user ID."""
    with db_cursor(commit=True) as cursor:
        cursor.execute(
            "INSERT INTO users (username, email, password) VALUES (%s, %s, %s)",
            (username.strip(), email.strip().lower(), password_hash),
        )
        return int(cursor.lastrowid)


def get_user_by_email(email: str) -> dict[str, Any] | None:
    """Fetch a user record by email address."""
    with db_cursor() as cursor:
        cursor.execute(
            "SELECT id, username, email, password, created_at FROM users WHERE email = %s",
            (email.strip().lower(),),
        )
        return cursor.fetchone()


def get_user_by_username(username: str) -> dict[str, Any] | None:
    """Fetch a user record by username."""
    with db_cursor() as cursor:
        cursor.execute(
            "SELECT id, username, email, password, created_at FROM users WHERE username = %s",
            (username.strip(),),
        )
        return cursor.fetchone()


def get_user_by_id(user_id: int) -> dict[str, Any] | None:
    """Fetch a user record by primary key ID."""
    with db_cursor() as cursor:
        cursor.execute(
            "SELECT id, username, email, created_at FROM users WHERE id = %s",
            (user_id,),
        )
        return cursor.fetchone()


# ---------------------------------------------------------------------------
# Memory & Detected Object Queries
# ---------------------------------------------------------------------------

def save_memory(
    user_id: int,
    image_path: str,
    annotated_image_path: str | None,
    source_type: str,
    detections: list[dict[str, Any]],
) -> int:
    """Store a memory and all its detected objects inside a single transaction."""
    conn = get_connection(include_db=True)
    cursor = conn.cursor()
    try:
        cursor.execute(
            """
            INSERT INTO memories (user_id, image_path, annotated_image_path, source_type)
            VALUES (%s, %s, %s, %s)
            """,
            (user_id, image_path, annotated_image_path, source_type),
        )
        memory_id = int(cursor.lastrowid)

        if detections:
            rows = []
            for det in detections:
                bbox = det.get("bbox") or [None, None, None, None]
                rows.append(
                    (
                        memory_id,
                        det["object_name"],
                        float(det["confidence_score"]),
                        bbox[0],
                        bbox[1],
                        bbox[2],
                        bbox[3],
                    )
                )
            cursor.executemany(
                """
                INSERT INTO detected_objects
                    (memory_id, object_name, confidence_score, bbox_x1, bbox_y1, bbox_x2, bbox_y2)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                rows,
            )

        conn.commit()
        return memory_id
    except Exception:
        conn.rollback()
        raise
    finally:
        cursor.close()
        conn.close()


def _attach_objects_to_memories(
    cursor: Any, memories: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Attach detected_objects list to each memory dictionary in one query."""
    if not memories:
        return memories

    memory_ids = [m["id"] for m in memories]
    placeholders = ", ".join(["%s"] * len(memory_ids))
    cursor.execute(
        f"""
        SELECT id, memory_id, object_name, confidence_score, bbox_x1, bbox_y1, bbox_x2, bbox_y2
        FROM detected_objects
        WHERE memory_id IN ({placeholders})
        ORDER BY confidence_score DESC
        """,
        tuple(memory_ids),
    )
    objects = cursor.fetchall()

    grouped: dict[int, list[dict[str, Any]]] = {mid: [] for mid in memory_ids}
    for obj in objects:
        grouped[obj["memory_id"]].append(obj)

    for mem in memories:
        mem["objects"] = grouped.get(mem["id"], [])
    return memories


def get_user_memories(
    user_id: int,
    object_filter: str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Retrieve memories belonging to a user, optionally filtered by object name."""
    with db_cursor() as cursor:
        params: list[Any] = [user_id]
        query = """
            SELECT DISTINCT m.id, m.user_id, m.image_path, m.annotated_image_path,
                   m.source_type, m.upload_date
            FROM memories m
        """
        if object_filter:
            query += """
                INNER JOIN detected_objects d ON d.memory_id = m.id
                WHERE m.user_id = %s AND LOWER(d.object_name) LIKE %s
            """
            params.append(f"%{object_filter.strip().lower()}%")
        else:
            query += " WHERE m.user_id = %s "

        query += " ORDER BY m.upload_date DESC, m.id DESC "
        if limit is not None:
            query += " LIMIT %s "
            params.append(int(limit))

        cursor.execute(query, tuple(params))
        memories = cursor.fetchall()
        return _attach_objects_to_memories(cursor, memories)


def get_memory_by_id(memory_id: int, user_id: int) -> dict[str, Any] | None:
    """Retrieve a single memory and its detected objects if owned by user_id."""
    with db_cursor() as cursor:
        cursor.execute(
            """
            SELECT id, user_id, image_path, annotated_image_path, source_type, upload_date
            FROM memories
            WHERE id = %s AND user_id = %s
            """,
            (memory_id, user_id),
        )
        memory = cursor.fetchone()
        if not memory:
            return None
        _attach_objects_to_memories(cursor, [memory])
        return memory


def delete_memory(memory_id: int, user_id: int) -> dict[str, Any] | None:
    """Delete a memory owned by user_id and return its file paths for cleanup."""
    with db_cursor(commit=True) as cursor:
        cursor.execute(
            """
            SELECT id, image_path, annotated_image_path
            FROM memories
            WHERE id = %s AND user_id = %s
            """,
            (memory_id, user_id),
        )
        memory = cursor.fetchone()
        if not memory:
            return None

        cursor.execute(
            "DELETE FROM memories WHERE id = %s AND user_id = %s",
            (memory_id, user_id),
        )
        return memory


def replace_memory_detections(
    memory_id: int,
    user_id: int,
    detections: list[dict[str, Any]],
) -> bool:
    """Replace all detected_objects for an existing user-owned memory inside a transaction."""
    conn = get_connection(include_db=True)
    cursor = conn.cursor()
    try:
        cursor.execute(
            "SELECT id FROM memories WHERE id = %s AND user_id = %s",
            (memory_id, user_id),
        )
        if cursor.fetchone() is None:
            return False

        cursor.execute("DELETE FROM detected_objects WHERE memory_id = %s", (memory_id,))
        if detections:
            rows = []
            for det in detections:
                bbox = det.get("bbox") or [None, None, None, None]
                rows.append(
                    (
                        memory_id,
                        det["object_name"],
                        float(det["confidence_score"]),
                        bbox[0],
                        bbox[1],
                        bbox[2],
                        bbox[3],
                    )
                )
            cursor.executemany(
                """
                INSERT INTO detected_objects
                    (memory_id, object_name, confidence_score, bbox_x1, bbox_y1, bbox_x2, bbox_y2)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                rows,
            )
        conn.commit()
        return True
    except Exception:
        conn.rollback()
        raise
    finally:
        cursor.close()
        conn.close()


def add_custom_object_tag(memory_id: int, user_id: int, object_name: str) -> bool:
    """Attach a manual/custom object tag (confidence 1.0) to a user-owned memory."""
    with db_cursor(commit=True) as cursor:
        cursor.execute(
            "SELECT id FROM memories WHERE id = %s AND user_id = %s",
            (memory_id, user_id),
        )
        if cursor.fetchone() is None:
            return False
        cursor.execute(
            """
            INSERT INTO detected_objects (memory_id, object_name, confidence_score)
            VALUES (%s, %s, %s)
            """,
            (memory_id, object_name.strip().lower(), 1.0),
        )
        return True


def remove_object_tag(memory_id: int, object_id: int, user_id: int) -> bool:
    """Delete a single detected object row if the parent memory belongs to user_id."""
    with db_cursor(commit=True) as cursor:
        cursor.execute(
            """
            DELETE d FROM detected_objects d
            INNER JOIN memories m ON m.id = d.memory_id
            WHERE d.id = %s AND d.memory_id = %s AND m.user_id = %s
            """,
            (object_id, memory_id, user_id),
        )
        return cursor.rowcount > 0


# ---------------------------------------------------------------------------
# Room Zones Queries (Phase 4)
# ---------------------------------------------------------------------------

def get_user_zones(user_id: int) -> list[dict[str, Any]]:
    """Return all room zones configured by user_id."""
    with db_cursor() as cursor:
        cursor.execute(
            """
            SELECT id, user_id, zone_name, zone_type, x1, y1, x2, y2, color, created_at
            FROM room_zones
            WHERE user_id = %s
            ORDER BY created_at ASC, id ASC
            """,
            (user_id,),
        )
        return cursor.fetchall()


def upsert_room_zone(
    user_id: int,
    zone_name: str,
    zone_type: str,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: str = "#38bdf8",
) -> int:
    """Create or update a named room zone with normalized [0..1] coordinates."""
    nx1, nx2 = sorted((max(0.0, min(1.0, float(x1))), max(0.0, min(1.0, float(x2)))))
    ny1, ny2 = sorted((max(0.0, min(1.0, float(y1))), max(0.0, min(1.0, float(y2)))))
    clean_name = zone_name.strip()

    with db_cursor(commit=True) as cursor:
        cursor.execute(
            "SELECT id FROM room_zones WHERE user_id = %s AND LOWER(zone_name) = LOWER(%s)",
            (user_id, clean_name),
        )
        existing = cursor.fetchone()
        if existing:
            cursor.execute(
                """
                UPDATE room_zones
                SET zone_name = %s, zone_type = %s, x1 = %s, y1 = %s, x2 = %s, y2 = %s, color = %s
                WHERE id = %s AND user_id = %s
                """,
                (clean_name, zone_type.strip() or "general", nx1, ny1, nx2, ny2, color, existing["id"], user_id),
            )
            return int(existing["id"])

        cursor.execute(
            """
            INSERT INTO room_zones (user_id, zone_name, zone_type, x1, y1, x2, y2, color)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (user_id, clean_name, zone_type.strip() or "general", nx1, ny1, nx2, ny2, color),
        )
        return int(cursor.lastrowid)


def delete_room_zone(zone_id: int, user_id: int) -> bool:
    """Delete a user-owned room zone."""
    with db_cursor(commit=True) as cursor:
        cursor.execute(
            "DELETE FROM room_zones WHERE id = %s AND user_id = %s",
            (zone_id, user_id),
        )
        return cursor.rowcount > 0


# ---------------------------------------------------------------------------
# Activity Memory & Current State Queries (Phases 5, 6, 7)
# ---------------------------------------------------------------------------

def upsert_object_state(
    user_id: int,
    track_key: str,
    object_name: str,
    current_location: str,
    tracking_status: str,
    confidence_score: float,
    previous_location: str | None = None,
    last_evidence_image: str | None = None,
) -> int:
    """Insert or update the current tracked state of a physical object."""
    with db_cursor(commit=True) as cursor:
        cursor.execute(
            """
            SELECT object_id, current_location, previous_location, last_evidence_image
            FROM object_current_state
            WHERE user_id = %s AND track_key = %s
            """,
            (user_id, track_key),
        )
        existing = cursor.fetchone()
        if existing:
            prev = previous_location if previous_location is not None else existing["previous_location"]
            img = last_evidence_image if last_evidence_image is not None else existing["last_evidence_image"]
            cursor.execute(
                """
                UPDATE object_current_state
                SET object_name = %s,
                    current_location = %s,
                    previous_location = %s,
                    last_seen_timestamp = NOW(),
                    tracking_status = %s,
                    confidence_score = %s,
                    last_evidence_image = %s
                WHERE object_id = %s AND user_id = %s
                """,
                (
                    object_name,
                    current_location,
                    prev,
                    tracking_status,
                    float(confidence_score),
                    img,
                    existing["object_id"],
                    user_id,
                ),
            )
            return int(existing["object_id"])

        cursor.execute(
            """
            INSERT INTO object_current_state
                (user_id, track_key, object_name, current_location, previous_location,
                 tracking_status, confidence_score, last_evidence_image)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                user_id,
                track_key,
                object_name,
                current_location,
                previous_location,
                tracking_status,
                float(confidence_score),
                last_evidence_image,
            ),
        )
        return int(cursor.lastrowid)


def get_object_states(user_id: int, limit: int = 50) -> list[dict[str, Any]]:
    """Fetch last-known locations and tracking statuses for user's objects."""
    with db_cursor() as cursor:
        cursor.execute(
            """
            SELECT object_id, user_id, track_key, object_name, current_location,
                   previous_location, last_seen_timestamp, tracking_status,
                   confidence_score, last_evidence_image
            FROM object_current_state
            WHERE user_id = %s
            ORDER BY last_seen_timestamp DESC, object_id DESC
            LIMIT %s
            """,
            (user_id, int(limit)),
        )
        return cursor.fetchall()


def record_object_event(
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
    """Persist an object lifecycle or movement event to object_events."""
    with db_cursor(commit=True) as cursor:
        cursor.execute(
            """
            INSERT INTO object_events
                (user_id, object_id, memory_id, object_name, previous_location,
                 current_location, event_type, confidence_score, evidence_image, is_confirmed)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                user_id,
                object_id,
                memory_id,
                object_name,
                previous_location,
                current_location,
                event_type,
                float(confidence_score),
                evidence_image,
                1 if is_confirmed else 0,
            ),
        )
        return int(cursor.lastrowid)


def record_person_event(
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
    """Persist an anonymous person entry/exit/interaction event to person_events."""
    with db_cursor(commit=True) as cursor:
        cursor.execute(
            """
            INSERT INTO person_events
                (user_id, anonymous_person_track_id, event_type, associated_object_id,
                 associated_object_name, location_zone, confidence_score, evidence_image, details)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                user_id,
                anonymous_person_track_id,
                event_type,
                associated_object_id,
                associated_object_name,
                location_zone,
                float(confidence_score),
                evidence_image,
                details,
            ),
        )
        return int(cursor.lastrowid)


def get_object_events(
    user_id: int,
    object_name: str | None = None,
    event_type: str | None = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Retrieve object events for a user with optional filters."""
    with db_cursor() as cursor:
        clauses = ["user_id = %s"]
        params: list[Any] = [user_id]
        if object_name:
            clauses.append("LOWER(object_name) LIKE %s")
            params.append(f"%{object_name.strip().lower()}%")
        if event_type:
            clauses.append("event_type = %s")
            params.append(event_type.strip())
        params.append(int(limit))
        where_sql = " AND ".join(clauses)
        cursor.execute(
            f"""
            SELECT event_id, user_id, object_id, memory_id, object_name,
                   previous_location, current_location, event_type, timestamp,
                   confidence_score, evidence_image, is_confirmed
            FROM object_events
            WHERE {where_sql}
            ORDER BY timestamp DESC, event_id DESC
            LIMIT %s
            """,
            tuple(params),
        )
        return cursor.fetchall()


def get_person_events(user_id: int, limit: int = 50) -> list[dict[str, Any]]:
    """Retrieve anonymous person entry/exit and interaction events."""
    with db_cursor() as cursor:
        cursor.execute(
            """
            SELECT event_id, user_id, anonymous_person_track_id, event_type,
                   timestamp, associated_object_id, associated_object_name,
                   location_zone, confidence_score, evidence_image, details
            FROM person_events
            WHERE user_id = %s
            ORDER BY timestamp DESC, event_id DESC
            LIMIT %s
            """,
            (user_id, int(limit)),
        )
        return cursor.fetchall()


def get_activity_timeline(user_id: int, limit: int = 40) -> list[dict[str, Any]]:
    """Merge object_events and person_events into a unified chronological feed."""
    obj_evts = get_object_events(user_id, limit=limit)
    per_evts = get_person_events(user_id, limit=limit)

    timeline: list[dict[str, Any]] = []
    for e in obj_evts:
        timeline.append(
            {
                "category": "object",
                "event_id": e["event_id"],
                "title": f"{e['object_name'].title()} {e['event_type'].replace('_', ' ')}",
                "event_type": e["event_type"],
                "object_name": e["object_name"],
                "previous_location": e["previous_location"],
                "current_location": e["current_location"],
                "actor": None,
                "timestamp": e["timestamp"],
                "confidence_score": e["confidence_score"],
                "evidence_image": e["evidence_image"],
                "is_confirmed": bool(e["is_confirmed"]),
            }
        )
    for p in per_evts:
        label = p["anonymous_person_track_id"]
        obj_part = f" ({p['associated_object_name']})" if p.get("associated_object_name") else ""
        timeline.append(
            {
                "category": "person",
                "event_id": p["event_id"],
                "title": f"{label} {p['event_type'].replace('_', ' ')}{obj_part}",
                "event_type": p["event_type"],
                "object_name": p.get("associated_object_name"),
                "previous_location": None,
                "current_location": p.get("location_zone") or "room",
                "actor": label,
                "timestamp": p["timestamp"],
                "confidence_score": p["confidence_score"],
                "evidence_image": p["evidence_image"],
                "details": p.get("details"),
                "is_confirmed": True,
            }
        )

    timeline.sort(key=lambda item: item["timestamp"], reverse=True)
    return timeline[:limit]


def delete_activity_event(category: str, event_id: int, user_id: int) -> str | None:
    """Delete an object or person event owned by user_id and return evidence_image path."""
    table = "object_events" if category == "object" else "person_events"
    with db_cursor(commit=True) as cursor:
        cursor.execute(
            f"SELECT evidence_image FROM {table} WHERE event_id = %s AND user_id = %s",
            (event_id, user_id),
        )
        row = cursor.fetchone()
        if not row:
            return None
        cursor.execute(
            f"DELETE FROM {table} WHERE event_id = %s AND user_id = %s",
            (event_id, user_id),
        )
        return row.get("evidence_image")


# ---------------------------------------------------------------------------
# Privacy Settings & Data Retention (Phase 10)
# ---------------------------------------------------------------------------

def get_privacy_settings(user_id: int) -> dict[str, Any]:
    """Return user's monitoring consent and retention settings (creating default if absent)."""
    with db_cursor(commit=True) as cursor:
        cursor.execute(
            """
            SELECT user_id, monitoring_consent, consent_timestamp, retention_days, blur_faces
            FROM user_privacy_settings
            WHERE user_id = %s
            """,
            (user_id,),
        )
        row = cursor.fetchone()
        if row:
            return row
        cursor.execute(
            """
            INSERT INTO user_privacy_settings (user_id, monitoring_consent, retention_days, blur_faces)
            VALUES (%s, 0, 30, 1)
            """,
            (user_id,),
        )
        return {
            "user_id": user_id,
            "monitoring_consent": 0,
            "consent_timestamp": None,
            "retention_days": 30,
            "blur_faces": 1,
        }


def update_privacy_settings(
    user_id: int,
    monitoring_consent: bool | None = None,
    retention_days: int | None = None,
    blur_faces: bool | None = None,
) -> dict[str, Any]:
    """Update monitoring consent, retention window, or face-blurring preference."""
    current = get_privacy_settings(user_id)
    new_consent = bool(current["monitoring_consent"]) if monitoring_consent is None else bool(monitoring_consent)
    new_days = max(1, min(365, int(retention_days if retention_days is not None else current["retention_days"])))
    new_blur = bool(current["blur_faces"]) if blur_faces is None else bool(blur_faces)

    with db_cursor(commit=True) as cursor:
        cursor.execute(
            """
            UPDATE user_privacy_settings
            SET monitoring_consent = %s,
                consent_timestamp = CASE WHEN %s = 1 AND consent_timestamp IS NULL THEN NOW() ELSE consent_timestamp END,
                retention_days = %s,
                blur_faces = %s
            WHERE user_id = %s
            """,
            (1 if new_consent else 0, 1 if new_consent else 0, new_days, 1 if new_blur else 0, user_id),
        )
    return get_privacy_settings(user_id)


def purge_expired_events(user_id: int, retention_days: int) -> list[str]:
    """Delete object/person events older than retention_days and return orphaned image paths."""
    days = max(1, int(retention_days))
    images: list[str] = []
    with db_cursor(commit=True) as cursor:
        cursor.execute(
            """
            SELECT evidence_image FROM object_events
            WHERE user_id = %s AND timestamp < DATE_SUB(NOW(), INTERVAL %s DAY)
              AND evidence_image IS NOT NULL
            """,
            (user_id, days),
        )
        images.extend(r["evidence_image"] for r in cursor.fetchall())

        cursor.execute(
            """
            SELECT evidence_image FROM person_events
            WHERE user_id = %s AND timestamp < DATE_SUB(NOW(), INTERVAL %s DAY)
              AND evidence_image IS NOT NULL
            """,
            (user_id, days),
        )
        images.extend(r["evidence_image"] for r in cursor.fetchall())

        cursor.execute(
            "DELETE FROM object_events WHERE user_id = %s AND timestamp < DATE_SUB(NOW(), INTERVAL %s DAY)",
            (user_id, days),
        )
        cursor.execute(
            "DELETE FROM person_events WHERE user_id = %s AND timestamp < DATE_SUB(NOW(), INTERVAL %s DAY)",
            (user_id, days),
        )
    return images


def clear_user_activity_history(user_id: int) -> list[str]:
    """Delete all live tracking state and activity events for user_id, returning evidence paths."""
    images: list[str] = []
    with db_cursor(commit=True) as cursor:
        for table in ("object_events", "person_events"):
            cursor.execute(
                f"SELECT evidence_image FROM {table} WHERE user_id = %s AND evidence_image IS NOT NULL",
                (user_id,),
            )
            images.extend(r["evidence_image"] for r in cursor.fetchall())

        cursor.execute("DELETE FROM person_events WHERE user_id = %s", (user_id,))
        cursor.execute("DELETE FROM object_events WHERE user_id = %s", (user_id,))
        cursor.execute("DELETE FROM object_current_state WHERE user_id = %s", (user_id,))
    return images


# ---------------------------------------------------------------------------
# Conversational QA Queries (Phase 8)
# ---------------------------------------------------------------------------

def query_object_qa(user_id: int, terms: list[str]) -> dict[str, Any]:
    """Fetch current states, object events, static memories, and person interactions for terms."""
    cleaned = [t.strip().lower() for t in terms if t.strip()]
    if not cleaned:
        return {"states": [], "events": [], "memories": [], "interactions": []}

    with db_cursor() as cursor:
        like_state = " OR ".join(["LOWER(object_name) LIKE %s"] * len(cleaned))
        like_params = [f"%{t}%" for t in cleaned]

        cursor.execute(
            f"""
            SELECT object_id, track_key, object_name, current_location, previous_location,
                   last_seen_timestamp, tracking_status, confidence_score, last_evidence_image
            FROM object_current_state
            WHERE user_id = %s AND ({like_state})
            ORDER BY last_seen_timestamp DESC
            LIMIT 10
            """,
            tuple([user_id] + like_params),
        )
        states = cursor.fetchall()

        cursor.execute(
            f"""
            SELECT event_id, object_id, object_name, previous_location, current_location,
                   event_type, timestamp, confidence_score, evidence_image, is_confirmed
            FROM object_events
            WHERE user_id = %s AND ({like_state})
            ORDER BY timestamp DESC, event_id DESC
            LIMIT 20
            """,
            tuple([user_id] + like_params),
        )
        events = cursor.fetchall()

        like_person = " OR ".join(["LOWER(associated_object_name) LIKE %s"] * len(cleaned))
        cursor.execute(
            f"""
            SELECT event_id, anonymous_person_track_id, event_type, timestamp,
                   associated_object_name, location_zone, confidence_score, evidence_image, details
            FROM person_events
            WHERE user_id = %s AND ({like_person})
            ORDER BY timestamp DESC, event_id DESC
            LIMIT 15
            """,
            tuple([user_id] + like_params),
        )
        interactions = cursor.fetchall()

    memories = search_memories_by_terms(user_id, cleaned)
    return {
        "states": states,
        "events": events,
        "memories": memories,
        "interactions": interactions,
    }


def query_events_by_time_window(user_id: int, target_hour: int, window_minutes: int = 45) -> dict[str, Any]:
    """Fetch object and person events around a given hour of day (local server time)."""
    start_min = max(0, target_hour * 60 - window_minutes)
    end_min = min(24 * 60 - 1, target_hour * 60 + window_minutes)
    with db_cursor() as cursor:
        cursor.execute(
            """
            SELECT event_id, object_name, previous_location, current_location,
                   event_type, timestamp, confidence_score, evidence_image
            FROM object_events
            WHERE user_id = %s
              AND (HOUR(timestamp) * 60 + MINUTE(timestamp)) BETWEEN %s AND %s
            ORDER BY timestamp DESC
            LIMIT 25
            """,
            (user_id, start_min, end_min),
        )
        obj_evts = cursor.fetchall()

        cursor.execute(
            """
            SELECT event_id, anonymous_person_track_id, event_type, timestamp,
                   associated_object_name, location_zone, confidence_score, evidence_image, details
            FROM person_events
            WHERE user_id = %s
              AND (HOUR(timestamp) * 60 + MINUTE(timestamp)) BETWEEN %s AND %s
            ORDER BY timestamp DESC
            LIMIT 25
            """,
            (user_id, start_min, end_min),
        )
        per_evts = cursor.fetchall()
    return {"object_events": obj_evts, "person_events": per_evts}


def query_moved_today(user_id: int) -> list[dict[str, Any]]:
    """Fetch all confirmed object movement events that occurred today."""
    with db_cursor() as cursor:
        cursor.execute(
            """
            SELECT event_id, object_name, previous_location, current_location,
                   event_type, timestamp, confidence_score, evidence_image
            FROM object_events
            WHERE user_id = %s AND event_type = 'moved' AND DATE(timestamp) = CURDATE()
            ORDER BY timestamp DESC
            """,
            (user_id,),
        )
        return cursor.fetchall()


def get_dashboard_stats(user_id: int) -> dict[str, Any]:
    """Compute summary statistics, recent memories, and recent detected objects."""
    with db_cursor() as cursor:
        cursor.execute(
            "SELECT COUNT(*) AS total_memories FROM memories WHERE user_id = %s",
            (user_id,),
        )
        total_memories = int(cursor.fetchone()["total_memories"])

        cursor.execute(
            """
            SELECT COUNT(*) AS total_objects,
                   COUNT(DISTINCT d.object_name) AS unique_objects
            FROM detected_objects d
            INNER JOIN memories m ON m.id = d.memory_id
            WHERE m.user_id = %s
            """,
            (user_id,),
        )
        obj_counts = cursor.fetchone()
        total_objects = int(obj_counts["total_objects"])
        unique_objects = int(obj_counts["unique_objects"])

        cursor.execute(
            """
            SELECT id, user_id, image_path, annotated_image_path, source_type, upload_date
            FROM memories
            WHERE user_id = %s
            ORDER BY upload_date DESC, id DESC
            LIMIT 6
            """,
            (user_id,),
        )
        recent_memories = _attach_objects_to_memories(cursor, cursor.fetchall())

        cursor.execute(
            """
            SELECT d.object_name, d.confidence_score, m.id AS memory_id, m.upload_date
            FROM detected_objects d
            INNER JOIN memories m ON m.id = d.memory_id
            WHERE m.user_id = %s
            ORDER BY m.upload_date DESC, d.confidence_score DESC
            LIMIT 12
            """,
            (user_id,),
        )
        recent_objects = cursor.fetchall()

        cursor.execute(
            """
            SELECT d.object_name, COUNT(*) AS occurrence_count,
                   MAX(m.upload_date) AS last_seen
            FROM detected_objects d
            INNER JOIN memories m ON m.id = d.memory_id
            WHERE m.user_id = %s
            GROUP BY d.object_name
            ORDER BY occurrence_count DESC, last_seen DESC
            LIMIT 8
            """,
            (user_id,),
        )
        top_objects = cursor.fetchall()

        return {
            "total_memories": total_memories,
            "total_objects": total_objects,
            "unique_objects": unique_objects,
            "recent_memories": recent_memories,
            "recent_objects": recent_objects,
            "top_objects": top_objects,
        }


def search_memories_by_terms(user_id: int, terms: list[str]) -> list[dict[str, Any]]:
    """Search user memories whose detected objects match any extracted keyword."""
    cleaned_terms = [t.strip().lower() for t in terms if t.strip()]
    if not cleaned_terms:
        return []

    with db_cursor() as cursor:
        like_clauses = " OR ".join(["LOWER(d.object_name) LIKE %s"] * len(cleaned_terms))
        params: list[Any] = [user_id] + [f"%{term}%" for term in cleaned_terms]

        cursor.execute(
            f"""
            SELECT m.id, m.user_id, m.image_path, m.annotated_image_path,
                   m.source_type, m.upload_date,
                   MAX(d.confidence_score) AS best_confidence,
                   COUNT(DISTINCT d.id) AS matched_count
            FROM memories m
            INNER JOIN detected_objects d ON d.memory_id = m.id
            WHERE m.user_id = %s AND ({like_clauses})
            GROUP BY m.id, m.user_id, m.image_path, m.annotated_image_path,
                     m.source_type, m.upload_date
            ORDER BY m.upload_date DESC, best_confidence DESC
            """,
            tuple(params),
        )
        memories = cursor.fetchall()
        return _attach_objects_to_memories(cursor, memories)
