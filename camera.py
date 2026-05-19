"""
Camera – Threaded capture pipeline.
Reads frames from webcam or RTSP/file fallback.
Maintains a ring-buffer of latest frames for consumption.
"""

import cv2
import time
import threading
import logging
import numpy as np
from collections import deque

logger = logging.getLogger("Camera")


class CameraStream:
    """
    Thread-safe camera capture with automatic fallback to synthetic noise.
    Maintains a deque of recent frames for multi-consumer access.
    """

    def __init__(
        self,
        source: int | str = 0,
        buffer_size: int = 4,
        target_fps: int = 30,
    ):
        self.source      = source
        self.target_fps  = target_fps
        self._frame_time = 1.0 / target_fps

        self._buffer: deque[np.ndarray] = deque(maxlen=buffer_size)
        self._lock   = threading.Lock()
        self._stop   = threading.Event()
        self._ready  = threading.Event()

        self._cap    = None
        self._thread = None
        self._fps    = 0.0
        self._frame_count = 0
        self._using_fallback = False

    # ── Lifecycle ────────────────────────────────────────────────────────────

    def start(self):
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        self._ready.wait(timeout=10)
        return self

    def stop(self):
        self._stop.set()
        if self._cap:
            self._cap.release()

    # ── Read ─────────────────────────────────────────────────────────────────

    def read(self) -> np.ndarray | None:
        with self._lock:
            if self._buffer:
                return self._buffer[-1].copy()
        return None

    @property
    def fps(self) -> float:
        return round(self._fps, 1)

    @property
    def using_fallback(self) -> bool:
        return self._using_fallback

    # ── Internal loop ────────────────────────────────────────────────────────

    def _open_camera(self) -> bool:
        self._cap = cv2.VideoCapture(self.source)
        if self._cap.isOpened():
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self._cap.set(cv2.CAP_PROP_FPS, self.target_fps)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            logger.info(f"[Camera] Opened source: {self.source}")
            return True
        logger.warning(f"[Camera] Cannot open source {self.source} -> falling back to synthetic")
        self._using_fallback = True
        return False

    def _synthetic_frame(self) -> np.ndarray:
        """Generate a believable synthetic noise frame for testing."""
        frame = np.random.randint(30, 80, (720, 1280, 3), dtype=np.uint8)
        ts = time.strftime("%Y-%m-%d  %H:%M:%S")
        cv2.putText(frame, f"[SYNTHETIC FEED]  {ts}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)
        cv2.putText(frame, "No camera detected – using simulated stream",
                    (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 100, 100), 1)
        return frame

    def _capture_loop(self):
        has_cam = self._open_camera()
        self._ready.set()

        t0 = time.time()
        fps_counter = 0

        while not self._stop.is_set():
            loop_start = time.time()

            if has_cam:
                ret, frame = self._cap.read()
                if not ret:
                    logger.warning("[Camera] Frame grab failed, retrying...")
                    time.sleep(0.1)
                    has_cam = self._open_camera()
                    continue
            else:
                frame = self._synthetic_frame()
                time.sleep(self._frame_time)

            with self._lock:
                self._buffer.append(frame)
                self._frame_count += 1

            fps_counter += 1
            elapsed = time.time() - t0
            if elapsed >= 1.0:
                self._fps = fps_counter / elapsed
                fps_counter = 0
                t0 = time.time()

            # Throttle to target FPS
            spent = time.time() - loop_start
            if spent < self._frame_time:
                time.sleep(self._frame_time - spent)
