"""
app.py
Main Flask application for Visual Memory Assistant.
Handles user authentication, image upload & webcam capture,
YOLO object detection integration, smart memory search, and dashboard views.
"""

from __future__ import annotations

from functools import wraps
from pathlib import Path
from typing import Any, Callable

from flask import (
    Flask,
    Response,
    flash,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from pymysql import MySQLError
from werkzeug.security import check_password_hash, generate_password_hash

from config import Config
import database as db
from detector import (
    detect_objects_and_annotate,
    render_highlighted_memory_bytes,
    save_webcam_capture,
    validate_and_save_upload,
)
from monitor import monitoring_manager
from qa_engine import answer_question
from search_engine import execute_memory_search, parse_search_query


def login_required(view: Callable[..., Any]) -> Callable[..., Any]:
    """Protect routes so only authenticated users can access them."""

    @wraps(view)
    def wrapped_view(*args: Any, **kwargs: Any) -> Any:
        if g.user is None:
            flash("Please log in to access your visual memories.", "warning")
            return redirect(url_for("login"))
        return view(*args, **kwargs)

    return wrapped_view


def _to_static_relpath(file_path: Path) -> str:
    """Convert an absolute path inside static/ to a forward-slash relative path."""
    return file_path.relative_to(Config.STATIC_DIR).as_posix()


def create_app(init_database: bool = True) -> Flask:
    """Application factory creating and configuring the Flask app."""
    app = Flask(__name__)
    app.config.from_object(Config)
    Config.ensure_directories()

    if init_database:
        try:
            db.init_db()
        except MySQLError as exc:
            app.logger.warning(
                "MySQL initialization skipped/failed at startup: %s. "
                "Verify MySQL is running and .env credentials are correct.",
                exc,
            )

    @app.before_request
    def load_logged_in_user() -> None:
        user_id = session.get("user_id")
        if user_id is None:
            g.user = None
            return
        try:
            g.user = db.get_user_by_id(int(user_id))
            if g.user is None:
                session.clear()
        except MySQLError:
            g.user = None

    @app.context_processor
    def inject_globals() -> dict[str, Any]:
        return {"current_user": g.get("user")}

    # ------------------------------------------------------------------
    # Authentication Routes
    # ------------------------------------------------------------------

    @app.route("/")
    def index():
        if g.user is not None:
            return redirect(url_for("dashboard"))
        return redirect(url_for("login"))

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if g.user is not None:
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            username = request.form.get("username", "").strip()
            email = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "")
            confirm_password = request.form.get("confirm_password", "")

            error = None
            if len(username) < 3:
                error = "Username must be at least 3 characters long."
            elif "@" not in email or "." not in email:
                error = "Please enter a valid email address."
            elif len(password) < 6:
                error = "Password must be at least 6 characters long."
            elif password != confirm_password:
                error = "Passwords do not match."

            if error is None:
                try:
                    if db.get_user_by_email(email):
                        error = "An account with this email already exists."
                    elif db.get_user_by_username(username):
                        error = "This username is already taken."
                    else:
                        password_hash = generate_password_hash(password)
                        user_id = db.create_user(username, email, password_hash)
                        session.clear()
                        session["user_id"] = user_id
                        flash("Account created successfully! Welcome to Visual Memory Assistant.", "success")
                        return redirect(url_for("dashboard"))
                except MySQLError as exc:
                    error = f"Database error during registration: {exc}"

            flash(error, "danger")

        return render_template("register.html")

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if g.user is not None:
            return redirect(url_for("dashboard"))

        if request.method == "POST":
            identifier = request.form.get("email", "").strip()
            password = request.form.get("password", "")

            error = None
            try:
                user = (
                    db.get_user_by_email(identifier)
                    if "@" in identifier
                    else db.get_user_by_username(identifier)
                )
                if user is None or not check_password_hash(user["password"], password):
                    error = "Invalid email/username or password."
                else:
                    session.clear()
                    session["user_id"] = user["id"]
                    flash(f"Welcome back, {user['username']}!", "success")
                    return redirect(url_for("dashboard"))
            except MySQLError as exc:
                error = f"Database connection error: {exc}"

            flash(error, "danger")

        return render_template("login.html")

    @app.route("/logout")
    def logout():
        session.clear()
        flash("You have been logged out.", "info")
        return redirect(url_for("login"))

    # ------------------------------------------------------------------
    # Dashboard & Memory Management Routes
    # ------------------------------------------------------------------

    @app.route("/dashboard")
    @login_required
    def dashboard():
        try:
            stats = db.get_dashboard_stats(g.user["id"])
            object_states = db.get_object_states(g.user["id"], limit=8)
            timeline = db.get_activity_timeline(g.user["id"], limit=8)
            movements = db.get_object_events(g.user["id"], event_type="moved", limit=6)
            zones = db.get_user_zones(g.user["id"])
            monitor_state = monitoring_manager.get_session(g.user["id"]).snapshot_state(zones)
        except MySQLError as exc:
            flash(f"Could not load dashboard from MySQL: {exc}", "danger")
            stats = {
                "total_memories": 0,
                "total_objects": 0,
                "unique_objects": 0,
                "recent_memories": [],
                "recent_objects": [],
                "top_objects": [],
            }
            object_states = []
            timeline = []
            movements = []
            zones = []
            monitor_state = {"active": False, "people": [], "objects": []}
        return render_template(
            "dashboard.html",
            stats=stats,
            object_states=object_states,
            timeline=timeline,
            movements=movements,
            zones=zones,
            monitor_state=monitor_state,
        )

    @app.route("/upload", methods=["GET", "POST"])
    @login_required
    def upload_memory():
        if request.method == "POST":
            webcam_data = request.form.get("webcam_image", "").strip()
            uploaded_file = request.files.get("image_file")

            saved_image_path: Path | None = None
            annotated_image_path: Path | None = None
            source_type = "upload"

            try:
                if webcam_data:
                    source_type = "webcam"
                    saved_image_path = save_webcam_capture(webcam_data, g.user["id"])
                elif uploaded_file and uploaded_file.filename:
                    source_type = "upload"
                    saved_image_path = validate_and_save_upload(uploaded_file, g.user["id"])
                else:
                    flash("Please choose an image file or capture a photo using the webcam.", "warning")
                    return redirect(url_for("upload_memory"))

                detections, annotated_image_path = detect_objects_and_annotate(saved_image_path)

                memory_id = db.save_memory(
                    user_id=g.user["id"],
                    image_path=_to_static_relpath(saved_image_path),
                    annotated_image_path=_to_static_relpath(annotated_image_path),
                    source_type=source_type,
                    detections=detections,
                )

                if detections:
                    names = ", ".join(sorted({d["object_name"] for d in detections}))
                    flash(
                        f"Memory saved! AI detected {len(detections)} object(s): {names}.",
                        "success",
                    )
                else:
                    flash(
                        "Memory saved, though no objects exceeded the confidence threshold.",
                        "info",
                    )

                return redirect(url_for("memory_detail", memory_id=memory_id))

            except ValueError as exc:
                flash(str(exc), "danger")
            except Exception as exc:
                # Clean up orphaned files if saving to DB failed
                for path in (saved_image_path, annotated_image_path):
                    if path and path.exists():
                        path.unlink(missing_ok=True)
                flash(f"Failed to process visual memory: {exc}", "danger")

            return redirect(url_for("upload_memory"))

        return render_template("upload.html")

    @app.route("/search")
    @login_required
    def search_memories():
        query = request.args.get("q", "").strip()
        search_result = None
        if query:
            try:
                search_result = execute_memory_search(g.user["id"], query)
            except MySQLError as exc:
                flash(f"Database search error: {exc}", "danger")
        return render_template("search.html", query=query, search_result=search_result)

    @app.route("/history")
    @login_required
    def memory_history():
        object_filter = request.args.get("object", "").strip()
        try:
            memories = db.get_user_memories(
                g.user["id"],
                object_filter=object_filter or None,
            )
        except MySQLError as exc:
            flash(f"Could not fetch memory history: {exc}", "danger")
            memories = []
        return render_template(
            "history.html",
            memories=memories,
            object_filter=object_filter,
        )

    @app.route("/memory/<int:memory_id>")
    @login_required
    def memory_detail(memory_id: int):
        try:
            memory = db.get_memory_by_id(memory_id, g.user["id"])
        except MySQLError as exc:
            flash(f"Database error: {exc}", "danger")
            return redirect(url_for("dashboard"))

        if memory is None:
            flash("Memory not found or you do not have permission to view it.", "warning")
            return redirect(url_for("memory_history"))

        return render_template("memory_detail.html", memory=memory)

    @app.route("/memory/<int:memory_id>/highlight")
    @login_required
    def highlight_memory_image(memory_id: int):
        """Serve the clean original memory image highlighting ONLY the searched object(s)."""
        memory = db.get_memory_by_id(memory_id, g.user["id"])
        if memory is None:
            return Response(status=404)

        img_path = Config.STATIC_DIR / memory["image_path"]
        if not img_path.exists():
            return Response(status=404)

        raw_q = request.args.get("q", "").strip()
        parsed = parse_search_query(raw_q) if raw_q else {"search_terms": []}
        terms = parsed["search_terms"] or ([raw_q.lower()] if raw_q else [])
        jpeg_bytes = render_highlighted_memory_bytes(img_path, memory.get("objects", []), terms)
        return Response(jpeg_bytes, mimetype="image/jpeg")

    @app.route("/memory/<int:memory_id>/delete", methods=["POST"])
    @login_required
    def delete_memory_route(memory_id: int):
        try:
            deleted = db.delete_memory(memory_id, g.user["id"])
            if deleted is None:
                flash("Memory not found.", "warning")
                return redirect(url_for("memory_history"))

            for rel_path in (deleted.get("image_path"), deleted.get("annotated_image_path")):
                if rel_path:
                    full_path = Config.STATIC_DIR / rel_path
                    if full_path.exists():
                        full_path.unlink(missing_ok=True)

            flash("Visual memory deleted.", "info")
        except MySQLError as exc:
            flash(f"Could not delete memory: {exc}", "danger")

        return redirect(url_for("memory_history"))

    @app.route("/memory/<int:memory_id>/reanalyze", methods=["POST"])
    @login_required
    def reanalyze_memory_route(memory_id: int):
        try:
            memory = db.get_memory_by_id(memory_id, g.user["id"])
            if memory is None:
                flash("Memory not found.", "warning")
                return redirect(url_for("memory_history"))

            image_full_path = Config.STATIC_DIR / memory["image_path"]
            if not image_full_path.exists():
                flash("Original image file could not be found on disk.", "danger")
                return redirect(url_for("memory_detail", memory_id=memory_id))

            detections, _ = detect_objects_and_annotate(image_full_path)
            db.replace_memory_detections(memory_id, g.user["id"], detections)

            if detections:
                names = ", ".join(sorted({d["object_name"] for d in detections}))
                flash(
                    f"Re-analysis complete! Detected {len(detections)} object(s): {names}.",
                    "success",
                )
            else:
                flash("Re-analysis complete, no objects exceeded the threshold.", "info")
        except Exception as exc:
            flash(f"Failed to re-analyze memory: {exc}", "danger")

        return redirect(url_for("memory_detail", memory_id=memory_id))

    @app.route("/memory/<int:memory_id>/add_object", methods=["POST"])
    @login_required
    def add_object_route(memory_id: int):
        object_name = request.form.get("object_name", "").strip().lower()
        if not object_name:
            flash("Please enter an object name to add.", "warning")
            return redirect(url_for("memory_detail", memory_id=memory_id))

        try:
            if db.add_custom_object_tag(memory_id, g.user["id"], object_name):
                flash(f"Added object tag '{object_name}'.", "success")
            else:
                flash("Memory not found.", "warning")
        except MySQLError as exc:
            flash(f"Database error: {exc}", "danger")

        return redirect(url_for("memory_detail", memory_id=memory_id))

    @app.route("/memory/<int:memory_id>/delete_object/<int:object_id>", methods=["POST"])
    @login_required
    def delete_object_route(memory_id: int, object_id: int):
        try:
            if db.remove_object_tag(memory_id, object_id, g.user["id"]):
                flash("Removed object tag.", "info")
            else:
                flash("Object tag not found.", "warning")
        except MySQLError as exc:
            flash(f"Database error: {exc}", "danger")

        return redirect(url_for("memory_detail", memory_id=memory_id))

    # ------------------------------------------------------------------
    # Real-Time Monitoring, Zones, Activity Timeline & QA Routes
    # ------------------------------------------------------------------

    @app.route("/monitor")
    @login_required
    def monitor_page():
        privacy = db.get_privacy_settings(g.user["id"])
        zones = db.get_user_zones(g.user["id"])
        state = monitoring_manager.get_session(g.user["id"]).snapshot_state(zones)
        object_states = db.get_object_states(g.user["id"], limit=15)
        return render_template(
            "monitor.html",
            privacy=privacy,
            zones=zones,
            monitor_state=state,
            object_states=object_states,
            monitor_interval_ms=Config.MONITOR_INTERVAL_MS,
        )

    @app.route("/api/monitor/consent", methods=["POST"])
    @login_required
    def monitor_consent_api():
        payload = request.get_json(silent=True) or {}
        consent = payload.get("monitoring_consent")
        retention_days = payload.get("retention_days")
        blur_faces = payload.get("blur_faces")
        updated = db.update_privacy_settings(
            g.user["id"],
            monitoring_consent=consent,
            retention_days=retention_days,
            blur_faces=blur_faces,
        )
        return jsonify({"ok": True, "privacy": updated})

    @app.route("/api/monitor/start", methods=["POST"])
    @login_required
    def monitor_start_api():
        privacy = db.get_privacy_settings(g.user["id"])
        payload = request.get_json(silent=True) or {}
        if payload.get("consent_accepted") is True and not privacy["monitoring_consent"]:
            privacy = db.update_privacy_settings(g.user["id"], monitoring_consent=True)

        if not privacy["monitoring_consent"]:
            return jsonify(
                {
                    "ok": False,
                    "error": "Explicit privacy consent is required before starting room monitoring.",
                }
            ), 403

        # Enforce configurable retention period on session start
        orphaned = db.purge_expired_events(g.user["id"], int(privacy["retention_days"]))
        for rel in orphaned:
            p = Config.STATIC_DIR / rel
            if p.exists():
                p.unlink(missing_ok=True)

        mode = str(payload.get("mode", "browser"))
        camera_index = int(payload.get("camera_index", 0))
        state = monitoring_manager.start(
            user_id=g.user["id"],
            mode=mode,
            blur_faces=bool(privacy["blur_faces"]),
            camera_index=camera_index,
        )
        return jsonify({"ok": True, "state": state})

    @app.route("/api/monitor/stop", methods=["POST"])
    @login_required
    def monitor_stop_api():
        state = monitoring_manager.stop(g.user["id"])
        return jsonify({"ok": True, "state": state})

    @app.route("/api/monitor/frame", methods=["POST"])
    @login_required
    def monitor_frame_api():
        payload = request.get_json(silent=True) or {}
        frame_data = payload.get("frame", "")
        force_high = bool(payload.get("force_high_recall", False))
        try:
            state = monitoring_manager.process_data_url(
                g.user["id"], frame_data, force_high_recall=force_high
            )
            return jsonify({"ok": True, "state": state})
        except ValueError as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400
        except Exception as exc:
            return jsonify({"ok": False, "error": f"Frame processing error: {exc}"}), 500

    @app.route("/api/monitor/state")
    @login_required
    def monitor_state_api():
        zones = db.get_user_zones(g.user["id"])
        state = monitoring_manager.get_session(g.user["id"]).snapshot_state(zones)
        return jsonify({"ok": True, "state": state})

    @app.route("/zones")
    @login_required
    def zones_page():
        zones = db.get_user_zones(g.user["id"])
        return render_template("zones.html", zones=zones)

    @app.route("/api/zones", methods=["GET", "POST"])
    @login_required
    def zones_api():
        if request.method == "GET":
            return jsonify({"ok": True, "zones": db.get_user_zones(g.user["id"])})

        payload = request.get_json(silent=True) or {}
        zone_name = str(payload.get("zone_name", "")).strip()
        if not zone_name:
            return jsonify({"ok": False, "error": "Zone name is required."}), 400

        try:
            zone_id = db.upsert_room_zone(
                user_id=g.user["id"],
                zone_name=zone_name,
                zone_type=str(payload.get("zone_type", "general")),
                x1=float(payload["x1"]),
                y1=float(payload["y1"]),
                x2=float(payload["x2"]),
                y2=float(payload["y2"]),
                color=str(payload.get("color", "#38bdf8")),
            )
            return jsonify({"ok": True, "zone_id": zone_id, "zones": db.get_user_zones(g.user["id"])})
        except (KeyError, TypeError, ValueError) as exc:
            return jsonify({"ok": False, "error": f"Invalid zone coordinates: {exc}"}), 400

    @app.route("/api/zones/<int:zone_id>", methods=["DELETE"])
    @login_required
    def delete_zone_api(zone_id: int):
        if db.delete_room_zone(zone_id, g.user["id"]):
            return jsonify({"ok": True, "zones": db.get_user_zones(g.user["id"])})
        return jsonify({"ok": False, "error": "Zone not found."}), 404

    @app.route("/activity")
    @login_required
    def activity_page():
        object_filter = request.args.get("object", "").strip()
        event_filter = request.args.get("type", "").strip()
        privacy = db.get_privacy_settings(g.user["id"])
        object_states = db.get_object_states(g.user["id"], limit=50)
        object_events = db.get_object_events(
            g.user["id"],
            object_name=object_filter or None,
            event_type=event_filter or None,
            limit=50,
        )
        person_events = db.get_person_events(g.user["id"], limit=40)
        timeline = db.get_activity_timeline(g.user["id"], limit=50)
        return render_template(
            "activity.html",
            privacy=privacy,
            object_states=object_states,
            object_events=object_events,
            person_events=person_events,
            timeline=timeline,
            object_filter=object_filter,
            event_filter=event_filter,
        )

    @app.route("/api/events/<category>/<int:event_id>/delete", methods=["POST"])
    @login_required
    def delete_activity_event_route(category: str, event_id: int):
        if category not in ("object", "person"):
            flash("Invalid event category.", "danger")
            return redirect(url_for("activity_page"))
        ev_img = db.delete_activity_event(category, event_id, g.user["id"])
        if ev_img:
            p = Config.STATIC_DIR / ev_img
            if p.exists():
                p.unlink(missing_ok=True)
        flash("Activity event deleted.", "info")
        return redirect(url_for("activity_page"))

    @app.route("/api/activity/purge", methods=["POST"])
    @login_required
    def purge_activity_route():
        privacy = db.get_privacy_settings(g.user["id"])
        days = int(request.form.get("retention_days", privacy["retention_days"]))
        db.update_privacy_settings(g.user["id"], retention_days=days)
        orphaned = db.purge_expired_events(g.user["id"], days)
        for rel in orphaned:
            p = Config.STATIC_DIR / rel
            if p.exists():
                p.unlink(missing_ok=True)
        flash(f"Retention updated ({days} days) and {len(orphaned)} expired snapshot(s) purged.", "success")
        return redirect(url_for("activity_page"))

    @app.route("/api/activity/clear", methods=["POST"])
    @login_required
    def clear_activity_route():
        monitoring_manager.stop(g.user["id"])
        orphaned = db.clear_user_activity_history(g.user["id"])
        for rel in orphaned:
            p = Config.STATIC_DIR / rel
            if p.exists():
                p.unlink(missing_ok=True)
        flash("All live activity logs and tracking states have been deleted.", "info")
        return redirect(url_for("activity_page"))

    @app.route("/qa", methods=["GET", "POST"])
    @login_required
    def qa_page():
        question = (
            request.form.get("q", "").strip()
            if request.method == "POST"
            else request.args.get("q", "").strip()
        )
        qa_result = answer_question(g.user["id"], question) if question else None
        return render_template("qa.html", question=question, qa_result=qa_result)

    @app.route("/api/qa", methods=["POST"])
    @login_required
    def qa_api():
        payload = request.get_json(silent=True) or {}
        question = str(payload.get("question", "")).strip()
        result = answer_question(g.user["id"], question)
        return jsonify({"ok": True, "result": result})

    @app.route("/api/health")
    def health_check():
        db_ok, db_msg = db.check_db_health()
        return jsonify({"status": "ok" if db_ok else "degraded", "database": db_msg})

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=Config.DEBUG)
