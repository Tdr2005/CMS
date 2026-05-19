"""
Algorithm 4 – Facial Recognition using Haar Cascade + LBPH
Exact: Extract video frames → Haar face detection → label with unique ID
→ RGB to grayscale → train LBPH recognizer → save model.
"""

import os
import cv2
import numpy as np
import logging
import json
from pathlib import Path

logger = logging.getLogger("FaceRecognizer")

CASCADE_PATH      = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
RECOGNIZER_PATH   = "models/face_recognizer.yml"
LABEL_MAP_PATH    = "models/face_labels.json"
FACE_IMG_SIZE     = (100, 100)
LBPH_RADIUS       = 2
LBPH_NEIGHBORS    = 16
LBPH_GRID_X       = 8
LBPH_GRID_Y       = 8
CONFIDENCE_THRESH = 65.0      # lower = more strict match (LBPH distance)


# ──────────────────────────────────────────────────────────────────────────────
# Algorithm 4 – Training
# ──────────────────────────────────────────────────────────────────────────────

def extract_faces_from_frame(
    frame: np.ndarray,
    cascade: cv2.CascadeClassifier,
    scale_factor: float = 1.1,
    min_neighbors: int = 5,
    min_size: tuple = (40, 40),
) -> list[tuple[np.ndarray, tuple]]:
    """
    Algorithm 4 Step 1-2: Extract face ROIs using Haar Cascade.
    Returns: list of (face_gray_100x100, (x,y,w,h))
    """
    # Algorithm 4: RGB → Grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=min_size,
        flags=cv2.CASCADE_SCALE_IMAGE
    )

    results = []
    for (x, y, w, h) in (faces if len(faces) > 0 else []):
        # Expand ROI slightly for better capture
        pad = int(0.1 * max(w, h))
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(frame.shape[1], x + w + pad)
        y2 = min(frame.shape[0], y + h + pad)

        face_roi = gray[y1:y2, x1:x2]
        face_roi = cv2.resize(face_roi, FACE_IMG_SIZE)
        results.append((face_roi, (x, y, w, h)))

    return results


def collect_faces_for_person(
    frames_or_path,
    unique_id: str,
    label_int: int,
    cascade: cv2.CascadeClassifier,
    max_frames: int = 60,
) -> tuple[list, list]:
    """
    Algorithm 4 Step 1-3:
      - Accept list of frames OR video path
      - Extract face ROIs via Haar
      - Assign label = label_int (unique per person)
    Returns (face_arrays, label_list)
    """
    face_arrays, labels = [], []

    if isinstance(frames_or_path, str) and os.path.isfile(frames_or_path):
        from algorithms.preprocess import extract_frames_from_video
        frames = extract_frames_from_video(frames_or_path, max_frames=max_frames)
    else:
        frames = frames_or_path[:max_frames]

    for frame in frames:
        detected = extract_faces_from_frame(frame, cascade)
        for face_gray, _ in detected:
            face_arrays.append(face_gray)
            labels.append(label_int)

    logger.info(f"[FaceRecognizer] Collected {len(face_arrays)} faces for ID={unique_id}")
    return face_arrays, labels


def train_face_recognizer(
    person_data: list[dict],  # [{"unique_id": str, "name": str, "role": str, "frames": [...]}]
    log_callback=None
) -> tuple[str, str]:
    """
    Algorithm 4 (exact):
      2. Haar Cascade face detection on each frame
      3. Label with unique numeric ID
      4. RGB → Grayscale (done inside extract_faces_from_frame)
      5. Train LBPH recognizer
      6. Save model → face_recognizer.yml
    Returns (recognizer_path, label_map_path)
    """
    def _log(msg):
        logger.info(msg)
        if log_callback:
            log_callback(msg)

    cascade = cv2.CascadeClassifier(CASCADE_PATH)
    if cascade.empty():
        raise RuntimeError("Haar cascade XML not found.")

    all_faces, all_labels = [], []
    label_map = {}   # int → {"unique_id": str, "name": str, "role": str}

    _log("[Algorithm 4] Step 2-3: Extracting & labelling faces from frames...")
    for label_int, person in enumerate(person_data):
        uid  = person["unique_id"]
        name = person.get("name", uid)
        role = person.get("role", "Suspect")

        frames = person.get("frames", [])
        if not frames:
            _log(f"  → Skipping {uid}: no frames provided")
            continue

        faces, labs = collect_faces_for_person(frames, uid, label_int, cascade)
        all_faces.extend(faces)
        all_labels.extend(labs)
        label_map[label_int] = {"unique_id": uid, "name": name, "role": role}
        _log(f"  → {uid} ({role}): {len(faces)} face samples")

    if not all_faces:
        _log("[Algorithm 4] WARNING: No faces found, cannot train LBPH.")
        return RECOGNIZER_PATH, LABEL_MAP_PATH

    _log(f"[Algorithm 4] Step 4: Training LBPH on {len(all_faces)} samples...")
    # Algorithm 4: LBPH Recognizer with tuned params
    recognizer = cv2.face.LBPHFaceRecognizer_create(
        radius=LBPH_RADIUS,
        neighbors=LBPH_NEIGHBORS,
        grid_x=LBPH_GRID_X,
        grid_y=LBPH_GRID_Y
    )
    recognizer.train(all_faces, np.array(all_labels, dtype=np.int32))

    os.makedirs("models", exist_ok=True)
    _log(f"[Algorithm 4] Step 5: Saving recognizer → {RECOGNIZER_PATH}")
    recognizer.save(RECOGNIZER_PATH)

    with open(LABEL_MAP_PATH, "w") as f:
        json.dump({str(k): v for k, v in label_map.items()}, f, indent=2)

    _log(f"[Algorithm 4] Done. Label map → {LABEL_MAP_PATH}")
    return RECOGNIZER_PATH, LABEL_MAP_PATH


def update_recognizer_with_new_person(
    unique_id: str,
    name: str,
    role: str,
    frames: list,
    log_callback=None
):
    """
    Incremental update: add a new person to existing recognizer.
    """
    existing_map = {}
    if os.path.exists(LABEL_MAP_PATH):
        with open(LABEL_MAP_PATH) as f:
            existing_map = json.load(f)

    new_int = max((int(k) for k in existing_map.keys()), default=-1) + 1
    existing_map[str(new_int)] = {"unique_id": unique_id, "name": name, "role": role}

    cascade = cv2.CascadeClassifier(CASCADE_PATH)
    faces, labels = collect_faces_for_person(frames, unique_id, new_int, cascade)

    if not faces:
        return 0

    recognizer = cv2.face.LBPHFaceRecognizer_create(
        radius=LBPH_RADIUS,
        neighbors=LBPH_NEIGHBORS,
        grid_x=LBPH_GRID_X,
        grid_y=LBPH_GRID_Y
    )

    if os.path.exists(RECOGNIZER_PATH):
        recognizer.read(RECOGNIZER_PATH)
        recognizer.update(faces, np.array(labels, dtype=np.int32))
    else:
        recognizer.train(faces, np.array(labels, dtype=np.int32))

    os.makedirs("models", exist_ok=True)
    recognizer.save(RECOGNIZER_PATH)
    with open(LABEL_MAP_PATH, "w") as f:
        json.dump(existing_map, f, indent=2)

    return len(faces)


# ──────────────────────────────────────────────────────────────────────────────
# Recognizer Class
# ──────────────────────────────────────────────────────────────────────────────

class FaceRecognizer:
    """Real-time Haar + LBPH face recognizer."""

    def __init__(self):
        self.cascade = cv2.CascadeClassifier(CASCADE_PATH)
        self.recognizer = None
        self.label_map: dict = {}
        self.ready = False
        self._load()

    def _load(self):
        try:
            if os.path.exists(RECOGNIZER_PATH):
                self.recognizer = cv2.face.LBPHFaceRecognizer_create(
                    radius=LBPH_RADIUS,
                    neighbors=LBPH_NEIGHBORS,
                    grid_x=LBPH_GRID_X,
                    grid_y=LBPH_GRID_Y
                )
                self.recognizer.read(RECOGNIZER_PATH)
                self.ready = True
                logger.info(f"[FaceRecognizer] Loaded: {RECOGNIZER_PATH}")
            if os.path.exists(LABEL_MAP_PATH):
                with open(LABEL_MAP_PATH) as f:
                    self.label_map = json.load(f)
        except Exception as e:
            logger.error(f"[FaceRecognizer] Load error: {e}")

    def reload(self):
        """Hot-reload after training."""
        self._load()

    def detect_and_recognize(self, frame: np.ndarray) -> list[dict]:
        """
        Detect all faces in frame + recognize known persons.
        Returns list of dicts: {unique_id, name, role, confidence, bbox}
        """
        detected = extract_faces_from_frame(frame, self.cascade)
        results = []

        for face_gray, (x, y, w, h) in detected:
            result = {
                "unique_id": "UNKNOWN",
                "name": "Unknown",
                "role": "Unknown",
                "lbph_distance": 9999.0,
                "recognized": False,
                "bbox": [x, y, x + w, y + h],
            }

            if self.ready and self.recognizer is not None:
                try:
                    label_int, distance = self.recognizer.predict(face_gray)
                    if distance < CONFIDENCE_THRESH:
                        info = self.label_map.get(str(label_int), {})
                        result.update({
                            "unique_id": info.get("unique_id", str(label_int)),
                            "name": info.get("name", f"Person_{label_int}"),
                            "role": info.get("role", "Unknown"),
                            "lbph_distance": round(distance, 2),
                            "recognized": True,
                        })
                except Exception as e:
                    logger.error(f"[FaceRecognizer] Recognition error: {e}")

            results.append(result)

        return results

    def draw(self, frame: np.ndarray, recognitions: list[dict]) -> np.ndarray:
        """Draw face boxes with identity labels."""
        for rec in recognitions:
            x1, y1, x2, y2 = rec["bbox"]
            name = rec["name"]
            role = rec["role"]
            dist = rec["lbph_distance"]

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
