-- ============================================================
-- Visual Memory Assistant - Complete MySQL Schema & Migrations
-- Includes original tables + Real-Time Activity & Tracking tables
-- ============================================================

CREATE DATABASE IF NOT EXISTS visual_memory_db
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE visual_memory_db;

-- 1. Users Table
CREATE TABLE IF NOT EXISTS users (
    id INT AUTO_INCREMENT PRIMARY KEY,
    username VARCHAR(80) NOT NULL UNIQUE,
    email VARCHAR(120) NOT NULL UNIQUE,
    password VARCHAR(255) NOT NULL,
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB;

-- 2. Memories Table (Static Uploads & Captures)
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
) ENGINE=InnoDB;

-- 3. Detected Objects Table (Per-Memory Detections)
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
) ENGINE=InnoDB;

-- 4. Room Zones Table (User-Defined Spatial Areas)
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
) ENGINE=InnoDB;

-- 5. Object Current State Table (Last-Known Location & Tracking Status)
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
) ENGINE=InnoDB;

-- 6. Object Events Table (Confirmed Appearance, Movement, Disappearance)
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
) ENGINE=InnoDB;

-- 7. Person Events Table (Anonymous Tracking & Human-Object Interactions)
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
) ENGINE=InnoDB;

-- 8. User Privacy & Retention Settings Table
CREATE TABLE IF NOT EXISTS user_privacy_settings (
    user_id INT PRIMARY KEY,
    monitoring_consent TINYINT(1) NOT NULL DEFAULT 0,
    consent_timestamp DATETIME NULL,
    retention_days INT NOT NULL DEFAULT 30,
    blur_faces TINYINT(1) NOT NULL DEFAULT 1,
    CONSTRAINT fk_privacy_user
        FOREIGN KEY (user_id) REFERENCES users(id)
        ON DELETE CASCADE
) ENGINE=InnoDB;
