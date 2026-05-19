"""
Crime Monitoring System (CMS) – Main Flask Application
Run: python cms.py
Open: http://localhost:5000
"""

import os
import sys
import cv2
import json
import time
import logging
import threading
import numpy as np
from datetime import datetime
from io import BytesIO

from flask import (
    Flask, Response, render_template, jsonify,
    request, redirect, url_for, send_from_directory
)
from flask_cors import CORS

# ── Logging ───────────────────────────────────────────────────────────────────
import io
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")),
        logging.FileHandler("logs/cms.log", mode="a", encoding="utf-8"),
    ]
)
logger = logging.getLogger("CMS")

# ── App factory ───────────────────────────────────────────────────────────────
app = Flask(__name__, template_folder="templates", static_folder="static")
app.secret_key = os.urandom(24)
CORS(app)

# ── Global state ──────────────────────────────────────────────────────────────
camera_stream = None
inference_pipeline = None
training_thread = None
training_status = {"running": False, "model": "", "log": []}
_status_lock = threading.Lock()


# ══════════════════════════════════════════════════════════════════════════════
#  Startup
# ══════════════════════════════════════════════════════════════════════════════

def startup():
    """Initialise DB, camera, and inference pipeline."""
    global camera_stream, inference_pipeline

    import database as db
    db.init_db()
    logger.info("[CMS] Database ready.")

    from camera import CameraStream
    camera_stream = CameraStream(source=0, target_fps=30)
    camera_stream.start()
    logger.info("[CMS] Camera started.")

    from inference import InferencePipeline
    inference_pipeline = InferencePipeline(camera_stream, db_log=True)
    inference_pipeline.start()
    logger.info("[CMS] Inference pipeline started.")


# ══════════════════════════════════════════════════════════════════════════════
#  MJPEG Stream
# ══════════════════════════════════════════════════════════════════════════════

def _encode_frame(frame: np.ndarray, quality: int = 60) -> bytes:
    # Downscale for faster JPEG encoding + lower bandwidth
    h, w = frame.shape[:2]
    max_w = 960
    if w > max_w:
        scale = max_w / w
        frame = cv2.resize(frame, (max_w, int(h * scale)), interpolation=cv2.INTER_AREA)
    params = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, buf = cv2.imencode(".jpg", frame, params)
    return buf.tobytes()


def _generate_stream():
    """MJPEG generator yielding annotated frames."""
    blank = np.zeros((480, 640, 3), np.uint8)
    cv2.putText(blank, "Initialising...", (160, 240),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (100, 200, 255), 2)

    while True:
        if inference_pipeline is None:
            jpg = _encode_frame(blank)
        else:
            result = inference_pipeline.get_latest()
            jpg = _encode_frame(result.frame)

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
        )
        time.sleep(0.05)  # ~20 fps max stream rate


# ══════════════════════════════════════════════════════════════════════════════
#  Routes – Pages
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return render_template("dashboard.html")

@app.route("/suspects")
def suspects():
    return render_template("suspects.html")

@app.route("/training")
def training():
    return render_template("training.html")

@app.route("/history")
def history():
    return render_template("history.html")

@app.route("/video_feed")
def video_feed():
    return Response(
        _generate_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# ══════════════════════════════════════════════════════════════════════════════
#  Routes – API
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/status")
def api_status():
    """Real-time detection state for dashboard polling."""
    if inference_pipeline is None:
        return jsonify({"ready": False})

    result = inference_pipeline.get_latest()
    camera_fps = camera_stream.fps if camera_stream else 0

    return jsonify({
        "ready":           result.processed,
        "fps":             result.fps or camera_fps,
        "alert":           result.alert,
        "weapon_count":    len(result.weapon_dets),
        "face_count":      len(result.face_results),
        "is_violent":      result.violence_result.get("is_violent", False),
        "violence_conf":   result.violence_result.get("confidence", 0.0),
        "using_fallback":  camera_stream.using_fallback if camera_stream else False,
        "timestamp":       datetime.now().isoformat(),
    })


@app.route("/api/alerts")
def api_alerts():
    import database as db
    limit = int(request.args.get("limit", 50))
    alerts = db.get_recent_alerts(limit)
    return jsonify(alerts)


@app.route("/api/alerts/stats")
def api_alert_stats():
    import database as db
    return jsonify(db.get_alert_stats())


@app.route("/api/suspects")
def api_suspects():
    import database as db
    return jsonify(db.get_all_suspects())


@app.route("/api/suspects/add", methods=["POST"])
def api_add_suspect():
    """Add a new suspect / law enforcer and train LBPH incrementally."""
    import database as db
    data = request.get_json()
    unique_id = data.get("unique_id", "").strip()
    name      = data.get("name", "").strip()
    role      = data.get("role", "Suspect")

    if not unique_id or not name:
        return jsonify({"error": "unique_id and name required"}), 400

    # Check if already exists
    existing = db.get_suspect_by_id(unique_id)
    if existing:
        return jsonify({"error": f"ID {unique_id} already registered"}), 409

    # ── Capture live face frames from camera ─────────────────────────────────
    frames = []
    if camera_stream:
        logger.info(f"[CMS] Capturing face frames for {unique_id}...")
        for _ in range(15):
            f = camera_stream.read()
            if f is not None:
                frames.append(f)
            time.sleep(0.03)

    if not frames:
        # Use synthetic faces for demo
        from algorithms.preprocess import preprocess_face_roi
        for _ in range(10):
            dummy = np.random.randint(100, 200, (200, 200, 3), dtype=np.uint8)
            frames.append(dummy)

    # ── Train LBPH incrementally ──────────────────────────────────────────────
    from algorithms.face_recognition_module import update_recognizer_with_new_person
    count = update_recognizer_with_new_person(unique_id, name, role, frames)

    db.add_suspect(unique_id, name, role, face_samples=count)

    # Hot-reload recognizer in inference pipeline
    if inference_pipeline:
        inference_pipeline.reload_face_recognizer()

    return jsonify({
        "success": True,
        "message": f"Added {name} ({role}) with {count} face samples."
    })


@app.route("/api/suspects/delete/<unique_id>", methods=["DELETE"])
def api_delete_suspect(unique_id):
    import database as db
    db.delete_suspect(unique_id)
    return jsonify({"success": True})


# ── Training ─────────────────────────────────────────────────────────────────

def _run_training(model_name: str):
    global training_status
    import database as db

    job_id = db.create_training_job(model_name)
    log_lines = []

    def log_cb(msg):
        log_lines.append(msg)
        with _status_lock:
            training_status["log"].append(msg)
        logger.info(msg)

    with _status_lock:
        training_status.update({"running": True, "model": model_name, "log": []})

    db.update_training_job(job_id, "running")

    try:
        if model_name == "weapon":
            from algorithms.weapon_detection import train_weapon_model
            train_weapon_model(log_callback=log_cb)
        elif model_name == "violence":
            from algorithms.violence_detection import train_violence_model
            train_violence_model(log_callback=log_cb)
        elif model_name == "face":
            import database as db2
            suspects = db2.get_all_suspects()
            if not suspects:
                log_cb("[Training] No suspects in DB. Add suspects first.")
            else:
                from algorithms.face_recognition_module import train_face_recognizer
                person_data = []
                for s in suspects:
                    frames = []
                    if camera_stream:
                        for _ in range(20):
                            f = camera_stream.read()
                            if f is not None:
                                frames.append(f)
                            time.sleep(0.05)
                    person_data.append({
                        "unique_id": s["unique_id"],
                        "name": s["name"],
                        "role": s["role"],
                        "frames": frames,
                    })
                train_face_recognizer(person_data, log_callback=log_cb)
                if inference_pipeline:
                    inference_pipeline.reload_face_recognizer()
        elif model_name == "all":
            from algorithms.weapon_detection   import train_weapon_model
            from algorithms.violence_detection import train_violence_model
            log_cb("=== Training Weapon Model ===")
            train_weapon_model(log_callback=log_cb)
            log_cb("=== Training Violence Model ===")
            train_violence_model(log_callback=log_cb)

        db.update_training_job(job_id, "done", "\n".join(log_lines))
    except Exception as e:
        err = f"Training failed: {e}"
        log_cb(err)
        db.update_training_job(job_id, "failed", err)
    finally:
        with _status_lock:
            training_status["running"] = False


@app.route("/api/train/<model_name>", methods=["POST"])
def api_train(model_name):
    if model_name not in ("weapon", "violence", "face", "all"):
        return jsonify({"error": "Invalid model name"}), 400

    with _status_lock:
        if training_status["running"]:
            return jsonify({"error": "Training already in progress"}), 409

    t = threading.Thread(target=_run_training, args=(model_name,), daemon=True)
    t.start()
    return jsonify({"success": True, "message": f"Training {model_name} started."})


@app.route("/api/train/status")
def api_train_status():
    with _status_lock:
        return jsonify(dict(training_status))


@app.route("/api/train/jobs")
def api_train_jobs():
    import database as db
    return jsonify(db.get_training_jobs(20))


# ══════════════════════════════════════════════════════════════════════════════
#  Main
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs",   exist_ok=True)

    startup()

    logger.info("=" * 60)
    logger.info("  Crime Monitoring System (CMS) – running on :5000")
    logger.info("  Dashboard → http://localhost:5000")
    logger.info("=" * 60)

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
        threaded=True,
        use_reloader=False,
    )
