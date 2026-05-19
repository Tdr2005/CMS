"""
Algorithm 1 – Pre-Processing Pipeline
Handles weapon images and violence video frames as per exact algorithm specification.
"""

import cv2
import numpy as np
import os
import random
from pathlib import Path


# ──────────────────────────────────────────────────────────────────────────────
# Core Transform Primitives
# ──────────────────────────────────────────────────────────────────────────────

def rescale_image(img: np.ndarray, target_size: tuple = (640, 640)) -> np.ndarray:
    """Rescale image to target (W, H) using INTER_LINEAR for upscale, INTER_AREA for downscale."""
    h, w = img.shape[:2]
    tw, th = target_size
    interp = cv2.INTER_AREA if w * h > tw * th else cv2.INTER_LINEAR
    return cv2.resize(img, (tw, th), interpolation=interp)


def rotate_image(img: np.ndarray, angle: float) -> np.ndarray:
    """Rotate image by given angle around center without cropping."""
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nW = int(h * sin + w * cos)
    nH = int(h * cos + w * sin)
    M[0, 2] += (nW - w) / 2
    M[1, 2] += (nH - h) / 2
    return cv2.warpAffine(img, M, (nW, nH), borderMode=cv2.BORDER_REFLECT)


def horizontal_flip(img: np.ndarray) -> np.ndarray:
    return cv2.flip(img, 1)


def vertical_flip(img: np.ndarray) -> np.ndarray:
    return cv2.flip(img, 0)


def random_brightness(img: np.ndarray, low: float = 0.5, high: float = 1.5) -> np.ndarray:
    """Apply random brightness factor – handles low-light challenge."""
    factor = random.uniform(low, high)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def enhance_low_light(img: np.ndarray) -> np.ndarray:
    """Auto-enhance dark frames using CLAHE on L-channel of LAB."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    enhanced = cv2.merge([l, a, b])
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


def is_low_light(img: np.ndarray, threshold: float = 60.0) -> bool:
    """Return True if average luminance is below threshold."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray)) < threshold


# ──────────────────────────────────────────────────────────────────────────────
# Algorithm 1-A: Weapon Image Pre-Processing
# ──────────────────────────────────────────────────────────────────────────────

def preprocess_weapon_image(
    img: np.ndarray,
    target_size: tuple = (640, 640),
    augment: bool = True
) -> list[np.ndarray]:
    """
    Algorithm 1 (Weapon Images):
      1. Rescale to target_size
      2. Rotate (±15°)
      3. Horizontal flip
      4. Vertical flip
    Returns list of all augmented variants.
    """
    img = rescale_image(img, target_size)

    variants = [img]  # original rescaled

    if augment:
        # Step 2: Rotate ±15°
        variants.append(rotate_image(img, 15))
        variants.append(rotate_image(img, -15))

        # Step 3: Horizontal flip
        hflip = horizontal_flip(img)
        variants.append(hflip)

        # Step 4: Vertical flip
        variants.append(vertical_flip(img))

        # Combined: hflip + rotate
        variants.append(rotate_image(hflip, 10))

    return variants


def preprocess_weapon_image_for_inference(
    img: np.ndarray,
    target_size: tuple = (640, 640)
) -> np.ndarray:
    """Single-pass pre-process for real-time weapon detection (no augment)."""
    if is_low_light(img):
        img = enhance_low_light(img)
    return rescale_image(img, target_size)


# ──────────────────────────────────────────────────────────────────────────────
# Algorithm 1-B: Violence Video Frame Pre-Processing
# ──────────────────────────────────────────────────────────────────────────────

def extract_frames_from_video(
    video_path: str,
    max_frames: int = 30,
    target_size: tuple = (128, 128)
) -> list[np.ndarray]:
    """
    Algorithm 1 (Violence Videos):
      1. Extract frames from video
      2. Rescale each frame
    Returns list of BGR frames at target_size.
    """
    cap = cv2.VideoCapture(video_path)
    frames = []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    step = max(1, total // max_frames)
    idx = 0
    while len(frames) < max_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(rescale_image(frame, target_size))
        idx += step
    cap.release()
    return frames


def preprocess_violence_frames(
    frames: list[np.ndarray],
    augment: bool = True
) -> list[np.ndarray]:
    """
    Algorithm 1 (Violence Videos – augmentation):
      3. Random brightness
      4. Rotate
      5. Flip
    """
    processed = []
    for frame in frames:
        processed.append(frame)  # original
        if augment:
            # Step 3: Random brightness (handles low-light)
            br = random_brightness(frame, 0.6, 1.4)
            processed.append(br)

            # Step 4: Rotate
            processed.append(rotate_image(frame, random.choice([-10, 10, 20, -20])))

            # Step 5: Horizontal flip
            processed.append(horizontal_flip(frame))
    return processed


def preprocess_frame_for_violence_inference(
    frame: np.ndarray,
    target_size: tuple = (128, 128)
) -> np.ndarray:
    """Single-pass: rescale + low-light fix for real-time violence check."""
    if is_low_light(frame):
        frame = enhance_low_light(frame)
    frame = rescale_image(frame, target_size)
    return frame


# ──────────────────────────────────────────────────────────────────────────────
# Face Pre-Processing (used by Algorithm 4)
# ──────────────────────────────────────────────────────────────────────────────

def preprocess_face_roi(
    face_roi: np.ndarray,
    target_size: tuple = (100, 100)
) -> np.ndarray:
    """
    Algorithm 4 helper:
      1. Rescale face ROI
      2. Convert RGB to Grayscale
    """
    face_roi = rescale_image(face_roi, target_size)
    gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
    # Equalize histogram for better LBPH performance
    gray = cv2.equalizeHist(gray)
    return gray


# ──────────────────────────────────────────────────────────────────────────────
# Generic frame pipeline (used by real-time inference)
# ──────────────────────────────────────────────────────────────────────────────

def pipeline_frame(frame: np.ndarray) -> dict:
    """
    Full inference pre-process for one live captured frame.
    Returns a dict of pre-processed variants ready for each detector.
    """
    if is_low_light(frame):
        frame = enhance_low_light(frame)

    return {
        "original": frame,
        "weapon_input": preprocess_weapon_image_for_inference(frame, (640, 640)),
        "violence_input": preprocess_frame_for_violence_inference(frame, (128, 128)),
    }
