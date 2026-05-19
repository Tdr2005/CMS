"""
Algorithm 2 – Weapon Detection using YOLOv5 (via Ultralytics)
Exact steps: image size, batch size, augmentation, labelling, YAML config,
load pre-trained yolov5s, train with exact hyperparameters/optimizer/epochs, save model.
"""

import os
import sys
import yaml
import shutil
import logging
import numpy as np
import cv2
from pathlib import Path

logger = logging.getLogger("WeaponDetector")

# Check YOLO availability once at module level
try:
    from ultralytics import YOLO as _YOLO_TEST
    YOLO_AVAILABLE = True
except (ImportError, OSError) as _e:
    YOLO_AVAILABLE = False
    logger.warning(f"[WeaponDetector] ultralytics/torch unavailable: {_e}")

# ──────────────────────────────────────────────────────────────────────────────
# Constants (Algorithm 2 exact parameters)
# ──────────────────────────────────────────────────────────────────────────────
IMG_SIZE      = 640          # Algorithm 2: image size
BATCH_SIZE    = 16           # Algorithm 2: batch size
EPOCHS        = 30           # Algorithm 2: epochs (bumped for better accuracy)
LEARNING_RATE = 0.01         # SGD initial lr
MOMENTUM      = 0.937
WEIGHT_DECAY  = 0.0005
MODEL_SAVE_PATH = "models/weapon.pt"

# COCO classes that represent weapons (used for pre-trained ZSL filtering)
WEAPON_CLASSES = {
    # COCO class_id → label
    43: "knife",
    76: "scissors",
}

# Custom labels added on top via fine-tuning
CUSTOM_WEAPON_LABELS = ["gun", "pistol", "rifle", "knife", "knife_large"]

# ──────────────────────────────────────────────────────────────────────────────
# Synthetic Training Data Generator (Algorithm 2 – dummy data for demo/test)
# ──────────────────────────────────────────────────────────────────────────────

def _generate_synthetic_weapon_images(
    output_dir: str,
    n_per_class: int = 30
) -> str:
    """
    Algorithm 1+2 combined: generate dummy weapon images + YOLO labels.
    Real deployment: replace with actual annotated dataset.
    """
    images_dir = os.path.join(output_dir, "images", "train")
    labels_dir = os.path.join(output_dir, "labels", "train")
    val_img_dir = os.path.join(output_dir, "images", "val")
    val_lbl_dir = os.path.join(output_dir, "labels", "val")

    for d in [images_dir, labels_dir, val_img_dir, val_lbl_dir]:
        os.makedirs(d, exist_ok=True)

    from algorithms.preprocess import preprocess_weapon_image

    for cls_idx, cls_name in enumerate(CUSTOM_WEAPON_LABELS):
        for i in range(n_per_class):
            # Create synthetic coloured gradient as "weapon image"
            img = np.zeros((640, 640, 3), dtype=np.uint8)
            colour = (
                (cls_idx * 40 + i * 5) % 256,
                (cls_idx * 70 + i * 3) % 256,
                (i * 7) % 256
            )
            cx, cy = 320, 320
            w_box = np.random.randint(80, 300)
            h_box = np.random.randint(30, 120)
            cv2.rectangle(img,
                          (cx - w_box // 2, cy - h_box // 2),
                          (cx + w_box // 2, cy + h_box // 2),
                          colour, -1)
            cv2.putText(img, cls_name, (cx - 40, cy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            # Algorithm 1 augmentation
            variants = preprocess_weapon_image(img, (640, 640), augment=True)
            for vi, var in enumerate(variants[:2]):  # limit to 2 variants for speed
                fname = f"{cls_name}_{i}_{vi}"
                is_val = (i % 5 == 0)
                img_out = os.path.join(val_img_dir if is_val else images_dir, fname + ".jpg")
                lbl_out = os.path.join(val_lbl_dir if is_val else labels_dir, fname + ".txt")
                cv2.imwrite(img_out, var)

                # YOLO label: class cx cy w h (normalised 0-1)
                bx, by, bw, bh = 0.5, 0.5, w_box / 640, h_box / 640
                with open(lbl_out, "w") as f:
                    f.write(f"{cls_idx} {bx:.6f} {by:.6f} {bw:.6f} {bh:.6f}\n")

    return output_dir


def _create_dataset_yaml(data_dir: str) -> str:
    """Algorithm 2: Create YAML dataset configuration."""
    yaml_path = os.path.join(data_dir, "weapon_dataset.yaml")
    cfg = {
        "path": os.path.abspath(data_dir),
        "train": "images/train",
        "val": "images/val",
        "nc": len(CUSTOM_WEAPON_LABELS),
        "names": CUSTOM_WEAPON_LABELS,
    }
    with open(yaml_path, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False)
    logger.info(f"[WeaponDetector] YAML saved → {yaml_path}")
    return yaml_path


# ──────────────────────────────────────────────────────────────────────────────
# Training – Algorithm 2 Exact Steps
# ──────────────────────────────────────────────────────────────────────────────

def train_weapon_model(
    data_dir: str = "data/weapons",
    epochs: int = EPOCHS,
    log_callback=None
) -> str:
    """
    Algorithm 2 (exact):
      1. Set image size (640) and batch size (16)
      2. Augment and label images
      3. Create YAML
      4. Load pre-trained YOLOv5s
      5. Train with: SGD, lr=0.01, momentum=0.937, weight_decay=0.0005
      6. Save model to weapon.pt
    Returns path to saved model.
    """
    from ultralytics import YOLO

    def _log(msg):
        logger.info(msg)
        if log_callback:
            log_callback(msg)

    _log("[Algorithm 2] Step 1: Image size=640, Batch=16")
    _log("[Algorithm 2] Step 2: Generating & augmenting weapon images...")
    _generate_synthetic_weapon_images(data_dir, n_per_class=20)

    _log("[Algorithm 2] Step 3: Creating YAML dataset config...")
    yaml_path = _create_dataset_yaml(data_dir)

    _log("[Algorithm 2] Step 4: Loading pre-trained YOLOv5s weights...")
    model = YOLO("yolov5su.pt")   # Ultralytics YOLOv5s (downloads on first run)

    _log(f"[Algorithm 2] Step 5: Training – epochs={epochs}, SGD, lr={LEARNING_RATE}")
    results = model.train(
        data=yaml_path,
        epochs=epochs,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        optimizer="SGD",
        lr0=LEARNING_RATE,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
        augment=True,           # Algorithm 2: augmentation ON
        project="models",
        name="weapon_run",
        exist_ok=True,
        verbose=False,
        device="cpu",           # falls back to GPU if available
        patience=10,
        save=True,
    )

    _log("[Algorithm 2] Step 6: Saving model → models/weapon.pt")
    best_path = str(results.save_dir / "weights" / "best.pt")
    os.makedirs("models", exist_ok=True)
    shutil.copy2(best_path, MODEL_SAVE_PATH)
    _log(f"[Algorithm 2] Model saved: {MODEL_SAVE_PATH}")
    return MODEL_SAVE_PATH


# ──────────────────────────────────────────────────────────────────────────────
# Detector Class
# ──────────────────────────────────────────────────────────────────────────────

class WeaponDetector:
    """Real-time YOLOv5 weapon detector."""

    def __init__(self, model_path: str = MODEL_SAVE_PATH, conf_thresh: float = 0.45):
        self.conf_thresh = conf_thresh
        self.model = None
        self.ready = False
        self._load_model(model_path)

    def _load_model(self, path: str):
        if not YOLO_AVAILABLE:
            logger.warning("[WeaponDetector] YOLO unavailable - weapon detection disabled. "
                           "Install Visual C++ Redistributable from https://aka.ms/vs/17/release/vc_redist.x64.exe")
            self.ready = False
            return
        from ultralytics import YOLO
        try:
            if os.path.exists(path):
                self.model = YOLO(path)
                logger.info(f"[WeaponDetector] Loaded fine-tuned model: {path}")
            else:
                self.model = YOLO("models/yolov5su.pt")
                logger.info("[WeaponDetector] Loaded base YOLOv5su (from models/COCO)")
            self.ready = True
        except Exception as e:
            logger.error(f"[WeaponDetector] Load failed: {e}")
            self.ready = False

    def detect(self, frame: np.ndarray) -> list[dict]:
        """
        Run inference on a single BGR frame.
        Returns list of dicts: {label, confidence, bbox:[x1,y1,x2,y2]}
        """
        if not self.ready or self.model is None:
            return []

        try:
            results = self.model(
                frame,
                imgsz=IMG_SIZE,
                conf=self.conf_thresh,
                verbose=False
            )
            detections = []
            for r in results:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    conf   = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                    # Determine label
                    if hasattr(r, 'names') and r.names:
                        label = r.names.get(cls_id, f"class_{cls_id}")
                    else:
                        label = WEAPON_CLASSES.get(cls_id, f"weapon_{cls_id}")

                    # Filter: only weapon-related classes from COCO if using base model
                    if not os.path.exists(MODEL_SAVE_PATH):
                        if cls_id not in WEAPON_CLASSES:
                            continue

                    detections.append({
                        "label": label,
                        "confidence": round(conf, 3),
                        "bbox": [x1, y1, x2, y2],
                    })
            return detections

        except Exception as e:
            logger.error(f"[WeaponDetector] Inference error: {e}")
            return []

    def draw(self, frame: np.ndarray, detections: list[dict]) -> np.ndarray:
        """Draw bounding boxes and labels on frame."""
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            label = f"{det['label']} {det['confidence']:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, label, (x1, max(y1 - 8, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        return frame
