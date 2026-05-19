"""
Inference Pipeline – Non-blocking parallel detection runner.
Display frames are always pushed at camera FPS (~30 fps).
Heavy ML detections run asynchronously and their results are
overlaid onto the display as soon as available.
"""

import cv2
import time
import threading
import logging
import numpy as np
from dataclasses import dataclass, field
from datetime import datetime

logger = logging.getLogger("Inference")


@dataclass
class FrameResult:
    """Snapshot of one fully-processed frame."""
    frame:             np.ndarray = field(default_factory=lambda: np.zeros((480, 640, 3), np.uint8))
    weapon_dets:       list       = field(default_factory=list)
    violence_result:   dict       = field(default_factory=dict)
    face_results:      list       = field(default_factory=list)
    alert:             dict       = field(default_factory=dict)
    fps:               float      = 0.0
    timestamp:         str        = field(default_factory=lambda: datetime.now().isoformat())
    processed:         bool       = False


class InferencePipeline:
    """
    Non-blocking parallel detection pipeline:
      Main loop  → grabs frames, annotates with cached results, publishes at high FPS
      Worker A   → weapon + violence detection (async, runs every N frames)
      Worker B   → face recognition (async, runs every M frames)

    Key design: the display loop NEVER blocks on ML inference.
    Detection results are written to shared state and picked up on next display cycle.
    """

    SKIP_WEAPON_FRAMES   = 5   # run weapon every N frames
    SKIP_VIOLENCE_FRAMES = 8   # run violence every N frames
    SKIP_FACE_FRAMES     = 3   # run face detection every N frames
    PROCESS_WIDTH        = 640 # downscale processing frames

    def __init__(self, camera_stream, db_log: bool = True):
        from algorithms.weapon_detection      import WeaponDetector
        from algorithms.violence_detection    import ViolenceDetector
        from algorithms.face_recognition_module import FaceRecognizer
        from algorithms.preprocess            import pipeline_frame

        self.camera   = camera_stream
        self.db_log   = db_log
        self._preproc = pipeline_frame

        self._weapon_det   = WeaponDetector()
        self._violence_det = ViolenceDetector()
        self._face_rec     = FaceRecognizer()

        self._latest_result = FrameResult()
        self._result_lock   = threading.Lock()

        self._stop   = threading.Event()
        self._thread = None

        # ── Shared detection state (written by workers, read by main loop) ───
        self._det_lock = threading.Lock()
        self._weapon_dets      = []
        self._violence_result  = {"label": "NonViolence", "confidence": 0.0, "is_violent": False}
        self._face_results     = []
        self._latest_alert     = None

        # Worker busy flags (prevent overlapping long-running detections)
        self._weapon_busy  = False
        self._face_busy    = False

        # Recent alert for deduplication
        self._last_alert_level = None
        self._frame_idx = 0

    # ── Lifecycle ────────────────────────────────────────────────────────────

    def start(self):
        self._thread = threading.Thread(target=self._display_loop, daemon=True)
        self._thread.start()
        logger.info("[Inference] Pipeline started (non-blocking mode).")
        return self

    def stop(self):
        self._stop.set()

    def get_latest(self) -> FrameResult:
        with self._result_lock:
            return self._latest_result

    def reload_face_recognizer(self):
        self._face_rec.reload()

    # ── Downscale helper ─────────────────────────────────────────────────────

    def _downscale(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        if w <= self.PROCESS_WIDTH:
            return frame
        scale = self.PROCESS_WIDTH / w
        return cv2.resize(frame, (self.PROCESS_WIDTH, int(h * scale)), interpolation=cv2.INTER_AREA)

    # ── Worker A: weapon + violence (runs in background thread) ──────────────

    def _worker_weapon_violence(self, weapon_inp, violence_inp, run_weapon, run_violence, is_fallback):
        try:
            with self._det_lock:
                weapon_dets = list(self._weapon_dets)
                violence_result = dict(self._violence_result)

            if run_weapon:
                weapon_dets = self._weapon_det.detect(weapon_inp)

            if is_fallback:
                violence_result = {
                    "label": "NonViolence", "confidence": 0.0,
                    "is_violent": False, "backend": "skipped"
                }
            elif run_violence:
                violence_result = self._violence_det.predict(violence_inp)

            with self._det_lock:
                self._weapon_dets = weapon_dets
                self._violence_result = violence_result
        except Exception as e:
            logger.error(f"[Inference] Weapon/violence worker error: {e}")
        finally:
            self._weapon_busy = False

    # ── Worker B: face recognition (runs in background thread) ───────────────

    def _worker_face(self, frame):
        try:
            face_results = self._face_rec.detect_and_recognize(frame)
            with self._det_lock:
                self._face_results = face_results
        except Exception as e:
            logger.error(f"[Inference] Face worker error: {e}")
        finally:
            self._face_busy = False

    # ── Main display loop (runs as fast as camera) ───────────────────────────

    def _display_loop(self):
        from algorithms.alert_engine import build_alert_context, evaluate_alert
        import database as db

        t0         = time.time()
        fps_frames = 0
        fps        = 0.0

        while not self._stop.is_set():
            frame = self.camera.read()
            if frame is None:
                time.sleep(0.01)
                continue

            self._frame_idx += 1
            fps_frames += 1
            elapsed = time.time() - t0
            if elapsed >= 1.0:
                fps = fps_frames / elapsed
                fps_frames = 0
                t0 = time.time()

            is_fallback = self.camera.using_fallback

            # ── Dispatch async detection workers (non-blocking) ───────────
            should_weapon   = (self._frame_idx % self.SKIP_WEAPON_FRAMES == 0)
            should_violence = (self._frame_idx % self.SKIP_VIOLENCE_FRAMES == 0)
            should_face     = (self._frame_idx % self.SKIP_FACE_FRAMES == 0)

            if (should_weapon or should_violence) and not self._weapon_busy:
                self._weapon_busy = True
                small = self._downscale(frame)
                preprocessed = self._preproc(small)
                weapon_inp   = preprocessed["weapon_input"]
                violence_inp = preprocessed["violence_input"]
                t = threading.Thread(
                    target=self._worker_weapon_violence,
                    args=(weapon_inp, violence_inp, should_weapon, should_violence, is_fallback),
                    daemon=True
                )
                t.start()

            if should_face and not self._face_busy:
                self._face_busy = True
                small = self._downscale(frame)
                t = threading.Thread(
                    target=self._worker_face,
                    args=(small,),
                    daemon=True
                )
                t.start()

            # ── Read latest detection results (lock-free read of cached) ──
            with self._det_lock:
                weapon_dets     = list(self._weapon_dets)
                violence_result = dict(self._violence_result)
                face_results    = list(self._face_results)

            # ── Algorithm 5: Alert evaluation (lightweight, always runs) ──
            ctx   = build_alert_context(weapon_dets, violence_result, face_results)
            alert = evaluate_alert(ctx)

            # ── Annotate on display frame ─────────────────────────────────
            annotated = frame.copy()

            # Scale bounding boxes from processed→display resolution
            disp_h, disp_w = frame.shape[:2]
            small_sample   = self._downscale(frame)
            proc_h, proc_w = small_sample.shape[:2]
            sx = disp_w / proc_w
            sy = disp_h / proc_h

            annotated = self._draw_scaled_weapons(annotated, weapon_dets, sx, sy)
            annotated = self._draw_scaled_faces(annotated, face_results, sx, sy)
            self._draw_hud(annotated, alert, fps, violence_result)

            # ── DB logging (debounced) ────────────────────────────────────
            if self.db_log:
                self._maybe_log_to_db(alert, weapon_dets, violence_result, face_results)

            result = FrameResult(
                frame=annotated,
                weapon_dets=weapon_dets,
                violence_result=violence_result,
                face_results=face_results,
                alert=alert.to_dict(),
                fps=fps,
                processed=True,
            )
            with self._result_lock:
                self._latest_result = result

            # Throttle display loop to avoid busy-spinning (~30 fps max)
            time.sleep(0.033)

    # ── Scaled drawing helpers ───────────────────────────────────────────────

    def _draw_scaled_weapons(self, frame, detections, sx, sy):
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            x1, y1 = int(x1 * sx), int(y1 * sy)
            x2, y2 = int(x2 * sx), int(y2 * sy)
            label = f"{det['label']} {det['confidence']:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, label, (x1, max(y1 - 8, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        return frame

    def _draw_scaled_faces(self, frame, recognitions, sx, sy):
        for rec in recognitions:
            x1, y1, x2, y2 = rec["bbox"]
            x1, y1 = int(x1 * sx), int(y1 * sy)
            x2, y2 = int(x2 * sx), int(y2 * sy)
            name = rec["name"]
            role = rec["role"]

            colour = (0, 255, 0) if rec["recognized"] else (255, 165, 0)
            if role == "Suspect":
                colour = (0, 0, 255)
            elif role == "Law Enforcer":
                colour = (0, 200, 255)

            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
            label = f"{name} ({role})" if rec["recognized"] else "Unknown"
            cv2.putText(frame, label, (x1, max(y1 - 8, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)
        return frame

    # ── HUD overlay ──────────────────────────────────────────────────────────

    def _draw_hud(self, frame, alert, fps, violence_result):
        h, w = frame.shape[:2]

        level   = alert.level
        colour  = {
            "Danger":  (0, 0, 255),
            "Caution": (0, 100, 255),
            "Warning": (0, 200, 255),
            "Observe": (0, 200, 0),
        }.get(level, (200, 200, 200))

        cv2.rectangle(frame, (0, 0), (w, 44), (20, 20, 20), -1)
        cv2.putText(frame, f"  CMS  |  {level.upper()}",
                    (8, 32), cv2.FONT_HERSHEY_DUPLEX, 0.9, colour, 2)

        cv2.putText(frame, f"FPS: {fps:.1f}",
                    (w - 130, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 180, 180), 1)

        ts = datetime.now().strftime("%H:%M:%S")
        cv2.putText(frame, ts,
                    (w - 130, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 120, 120), 1)

    # ── DB logging (debounced) ───────────────────────────────────────────────

    _last_db_ts = 0.0

    def _maybe_log_to_db(self, alert, weapon_dets, violence_result, face_results):
        import database as db
        now = time.time()
        changed = alert.level != self._last_alert_level
        periodic = (now - self._last_db_ts) >= 5.0

        if not (changed or periodic):
            return

        self._last_alert_level = alert.level
        self._last_db_ts       = now

        ctx = alert.context
        alert_id = db.log_alert(
            level=alert.level,
            description=alert.description,
            suspect_id=ctx.recognized_id,
            wd=ctx.WD,
            fd=ctx.FD,
            fl=ctx.Fl,
            abd=ctx.ABD,
            ipeto=ctx.IPETO,
            confidence=ctx.weapon_conf,
        )
        for det in weapon_dets:
            db.log_detection(alert_id, "weapon", det["label"], det["confidence"], det["bbox"])
        if violence_result.get("is_violent"):
            db.log_detection(alert_id, "violence", violence_result["label"],
                             violence_result["confidence"], [])
        for fr in face_results:
            if fr.get("recognized"):
                db.log_detection(alert_id, "face", fr["name"],
                                 1 - fr["lbph_distance"] / 100, fr["bbox"])
