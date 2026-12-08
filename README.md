# Visual Memory Assistant (Real-Time Activity & Object Tracking Edition)

An AI-powered personal visual memory & room monitoring system built with **Python, Flask, Bootstrap 5, MySQL, OpenCV, Pillow, YOLOv8 (COCO + OpenImages V7 + YOLO-World), YOLO-Pose, and ByteTrack-style Multi-Object Tracking**.

---

## 1. Key Capabilities

- **Photo Memory Indexing (`/upload`, `/search`, `/history`)**: Upload images or capture snapshots, run a 3-model YOLO ensemble (`yolov8n.pt` + `yolov8s-oiv7.pt` + `yolov8s-worldv2.pt`) with cross-model consensus merging, inspect bounding boxes, add/remove tags, and search visually.
- **Real-Time Room Monitoring (`/monitor`)**: Stream webcam frames (browser WebRTC or local OpenCV camera), apply OpenCV scene-change gating to skip static idle frames (saving CPU), and run tiered YOLO + YOLO-Pose inference.
- **ByteTrack-Style Object & Anonymous Person Tracking ([tracker.py](file:///c:/Users/aksha/Documents/PROJECTS/Visual_memory_assistent/tracker.py))**: Maintains persistent track IDs for household items (`keys#1`, `wallet#1`, `laptop#1`, `mobile phone#1`) and anonymous people (`Person-1`, `Person-2` — strictly no facial recognition).
- **Room Zone Mapping (`/zones`, [zones.py](file:///c:/Users/aksha/Documents/PROJECTS/Visual_memory_assistent/zones.py))**: Draw custom room zones (`Table`, `Couch`, `Bed`, `Shelf`, `Door`, `Cupboard`) over your webcam view and store normalized coordinates in MySQL.
- **Temporal Movement & Pose Interaction Detection ([activity_analyzer.py](file:///c:/Users/aksha/Documents/PROJECTS/Visual_memory_assistent/activity_analyzer.py))**: Confirms zone transitions only after `STABILITY_FRAMES` (default `3`) consecutive detections to eliminate flicker, and uses `yolov8n-pose.pt` wrist keypoints + cohesive motion to detect `approaching`, `picking_up`, `carrying`, `placing`, and `interacting` only when visual evidence exceeds `MIN_INTERACTION_CONFIDENCE`.
- **Evidence-Grounded QA Assistant (`/qa`, [qa_engine.py](file:///c:/Users/aksha/Documents/PROJECTS/Visual_memory_assistent/qa_engine.py))**: Answers questions like *"Where are my keys?"*, *"When was my laptop moved?"*, *"Who entered the room?"*, *"What objects were moved today?"*, and *"What happened around 10 AM?"* strictly from MySQL evidence.
- **Privacy & Retention Controls (`/activity`)**: Requires explicit monitoring consent, blurs faces on saved event snapshots by default, stores only event snapshots (never raw video streams), supports configurable retention days (`EVENT_RETENTION_DAYS`), and lets users delete individual events or clear all activity history.

---

## 2. Project Structure

```text
Visual_memory_assistent/
├── app.py                  # Flask routes, auth, monitoring/zone/activity/QA APIs
├── config.py               # Environment, model, threshold, and retention config
├── database.py             # PyMySQL schema auto-init, activity & QA queries
├── detector.py             # 3-model YOLO ensemble + YOLO-Pose keypoint detector
├── tracker.py              # ByteTrack-style two-stage multi-object & person tracker
├── zones.py                # Spatial zone containment & overlay rendering
├── activity_analyzer.py    # Temporal movement confirmation, pose interactions & privacy blur
├── monitor.py              # Real-time monitoring manager & scene-change CPU gating
├── search_engine.py        # Object search query parser & synonym mapper
├── qa_engine.py            # Evidence-grounded conversational QA engine
├── schema.sql              # Complete MySQL schema (8 tables)
├── requirements.txt        # Python dependencies
├── static/
│   ├── css/style.css
│   ├── js/main.js
│   ├── js/webcam.js
│   ├── js/monitor.js
│   ├── js/zones.js
│   ├── uploads/
│   ├── annotated/
│   └── events/
├── templates/
│   ├── base.html, login.html, register.html
│   ├── dashboard.html, upload.html, search.html, history.html, memory_detail.html
│   ├── monitor.html, zones.html, activity.html, qa.html
└── tests/
    └── test_app.py
```

---

## 3. Setup, Migration & Running

### Install Dependencies
```powershell
cd C:\Users\aksha\Documents\PROJECTS\Visual_memory_assistent
python -m venv --system-site-packages .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

### Apply / Migrate MySQL Schema
`app.py` automatically creates missing tables on startup via `db.init_db()`, or you can run `schema.sql` directly:
```powershell
mysql -u root -p < schema.sql
```

### Run the Application
```powershell
.\.venv\Scripts\python.exe app.py
```
Open **`http://127.0.0.1:5000`**.

### Run Automated Tests
```powershell
.\.venv\Scripts\pytest.exe -v
```
