"""
config.py
Centralized configuration for Visual Memory Assistant.
Loads environment variables from .env if present and defines paths,
MySQL credentials, upload limits, and YOLO settings.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


class Config:
    """Application configuration class."""

    # Flask settings
    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-visual-memory-secret-key-2026")
    DEBUG = os.environ.get("FLASK_DEBUG", "False").lower() in ("1", "true", "yes")

    # File storage settings
    STATIC_DIR = BASE_DIR / "static"
    UPLOAD_FOLDER = STATIC_DIR / "uploads"
    ANNOTATED_FOLDER = STATIC_DIR / "annotated"
    EVENT_FOLDER = STATIC_DIR / "events"
    ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB max upload size

    # MySQL database settings
    MYSQL_HOST = os.environ.get("MYSQL_HOST", "localhost")
    MYSQL_PORT = int(os.environ.get("MYSQL_PORT", "3306"))
    MYSQL_USER = os.environ.get("MYSQL_USER", "root")
    MYSQL_PASSWORD = os.environ.get("MYSQL_PASSWORD", "")
    MYSQL_DATABASE = os.environ.get("MYSQL_DATABASE", "visual_memory_db")

    # YOLO model settings (3-model ensemble + pose)
    YOLO_MODEL_PATH = os.environ.get("YOLO_MODEL_PATH", "yolov8n.pt")
    YOLO_OIV7_MODEL_PATH = os.environ.get("YOLO_OIV7_MODEL_PATH", "yolov8s-oiv7.pt")
    YOLO_WORLD_MODEL_PATH = os.environ.get("YOLO_WORLD_MODEL_PATH", "yolov8s-worldv2.pt")
    YOLO_POSE_MODEL_PATH = os.environ.get("YOLO_POSE_MODEL_PATH", "yolov8n-pose.pt")
    YOLO_CONFIDENCE_THRESHOLD = float(os.environ.get("YOLO_CONFIDENCE_THRESHOLD", "0.20"))
    YOLO_IMAGE_SIZE = int(os.environ.get("YOLO_IMAGE_SIZE", "960"))

    # Real-time monitoring, stabilization & privacy retention
    MONITOR_INTERVAL_MS = int(os.environ.get("MONITOR_INTERVAL_MS", "900"))
    STABILITY_FRAMES = int(os.environ.get("STABILITY_FRAMES", "3"))
    MISSING_FRAMES = int(os.environ.get("MISSING_FRAMES", "6"))
    EVENT_RETENTION_DAYS = int(os.environ.get("EVENT_RETENTION_DAYS", "30"))
    MIN_INTERACTION_CONFIDENCE = float(os.environ.get("MIN_INTERACTION_CONFIDENCE", "0.55"))

    @classmethod
    def ensure_directories(cls) -> None:
        """Create required upload, annotated, and event evidence directories if missing."""
        cls.UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
        cls.ANNOTATED_FOLDER.mkdir(parents=True, exist_ok=True)
        cls.EVENT_FOLDER.mkdir(parents=True, exist_ok=True)
