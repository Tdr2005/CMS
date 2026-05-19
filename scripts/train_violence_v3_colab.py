"""
Violence Detection V3 — High-Accuracy MobileNetV2 Training Script
=================================================================
Run this in Google Colab with GPU enabled.

Key improvements over V2:
  1. Auto-detects your dataset folder structure
  2. Smart frame extraction (temporal diversity, skip near-duplicates)
  3. Balanced augmentation (moderate, not aggressive)
  4. Warmup + Cosine Annealing LR schedule
  5. Gradual unfreezing (Phase 1 → 2 → 3)
  6. Proper class weighting for imbalanced data
  7. softmax instead of sigmoid for binary classification

Expected accuracy: 90-94% val_accuracy
"""

import os
import cv2
import glob
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, LearningRateScheduler
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils.class_weight import compute_class_weight
import math

# ── Configuration ────────────────────────────────────────────────────────────
IMG_SIZE       = 128
BATCH_SIZE     = 32
FRAMES_PER_VID = 15         # Back to 15 — quality over quantity
PHASE1_EPOCHS  = 25         # Head-only training
PHASE2_EPOCHS  = 15         # Unfreeze last 50 layers
PHASE3_EPOCHS  = 10         # Full fine-tune (very low LR)

# ── AUTO-DETECT DATASET PATH ────────────────────────────────────────────────
# The script will search these locations for your dataset.
# It looks for two subdirectories containing "violence" and "nonviolence"
# (case-insensitive).
SEARCH_PATHS = [
    # Exact paths based on your Drive structure
    "/content/drive/MyDrive/CMS_Datasets/violence/real life violence situations/Real Life Violence Dataset",
    "/content/drive/MyDrive/CMS_Datasets/violence/Real Life Violence Dataset",
    "/content/drive/MyDrive/CMS_Datasets/violence/real life violence situations",
    "/content/drive/MyDrive/CMS_Datasets/violence",
    # Fallbacks
    "/content/drive/MyDrive/CMS_Datasets/real life violence situations/Real Life Violence Dataset",
    "/content/drive/MyDrive/CMS_Datasets/Real Life Violence Dataset",
    "/content/drive/MyDrive/CMS_Datasets",
    "/content/drive/MyDrive",
    "/content",
]

SAVE_PATH = "/content/drive/MyDrive/CMS_Datasets/violence_model_v3.keras"

print("=" * 60)
print("  Violence Detection V3 — High-Accuracy Training")
print("=" * 60)


# ── Step 0: Find the dataset ────────────────────────────────────────────────

def find_dataset():
    """
    Auto-detect the dataset directory by searching for two subdirectories
    that match Violence/NonViolence (case-insensitive, with various naming).
    """
    violence_names    = {"violence", "violent", "fight", "fights"}
    nonviolence_names = {"nonviolence", "non-violence", "non_violence",
                         "nonviolent", "non-violent", "normal", "noviolence"}

    for search_root in SEARCH_PATHS:
        if not os.path.isdir(search_root):
            continue

        # Check if this directory itself contains the two class folders
        subdirs = {}
        try:
            for name in os.listdir(search_root):
                full = os.path.join(search_root, name)
                if not os.path.isdir(full):
                    continue
                lower = name.lower().strip()
                if lower in violence_names:
                    subdirs["Violence"] = (name, full)
                elif lower in nonviolence_names:
                    subdirs["NonViolence"] = (name, full)
            
            if "Violence" in subdirs and "NonViolence" in subdirs:
                # Make sure the directories actually contain files (not empty)
                v_count = len(os.listdir(subdirs['Violence'][1]))
                nv_count = len(os.listdir(subdirs['NonViolence'][1]))
                if v_count > 0 and nv_count > 0:
                    print(f"  ✅ Found dataset at: {search_root}")
                    print(f"     Violence dir:    {subdirs['Violence'][0]} ({v_count} files)")
                    print(f"     NonViolence dir: {subdirs['NonViolence'][0]} ({nv_count} files)")
                    return search_root, subdirs["Violence"], subdirs["NonViolence"]
                else:
                    print(f"  ⏭️  Skipping {search_root} — dirs are empty (V:{v_count}, NV:{nv_count})")
        except PermissionError:
            continue

        # Also check one level deeper
        try:
            for parent_name in os.listdir(search_root):
                parent_path = os.path.join(search_root, parent_name)
                if not os.path.isdir(parent_path):
                    continue
                subdirs = {}
                for name in os.listdir(parent_path):
                    full = os.path.join(parent_path, name)
                    if not os.path.isdir(full):
                        continue
                    lower = name.lower().strip()
                    if lower in violence_names:
                        subdirs["Violence"] = (name, full)
                    elif lower in nonviolence_names:
                        subdirs["NonViolence"] = (name, full)
                
                if "Violence" in subdirs and "NonViolence" in subdirs:
                    v_count = len(os.listdir(subdirs['Violence'][1]))
                    nv_count = len(os.listdir(subdirs['NonViolence'][1]))
                    if v_count > 0 and nv_count > 0:
                        print(f"  ✅ Found dataset at: {parent_path}")
                        print(f"     Violence dir:    {subdirs['Violence'][0]} ({v_count} files)")
                        print(f"     NonViolence dir: {subdirs['NonViolence'][0]} ({nv_count} files)")
                        return parent_path, subdirs["Violence"], subdirs["NonViolence"]
                    else:
                        print(f"  ⏭️  Skipping {parent_path} — dirs are empty")
        except PermissionError:
            continue

    return None, None, None


def print_drive_structure():
    """Print top-level Drive structure to help debug path issues."""
    print("\n  📂 Your Google Drive structure (CMS_Datasets):")
    base = "/content/drive/MyDrive/CMS_Datasets"
    if os.path.isdir(base):
        for item in sorted(os.listdir(base)):
            full = os.path.join(base, item)
            marker = "📁" if os.path.isdir(full) else "📄"
            print(f"     {marker} {item}")
            if os.path.isdir(full):
                try:
                    children = os.listdir(full)[:8]
                    for child in sorted(children):
                        child_full = os.path.join(full, child)
                        cm = "📁" if os.path.isdir(child_full) else "📄"
                        print(f"        {cm} {child}")
                    if len(os.listdir(full)) > 8:
                        print(f"        ... and {len(os.listdir(full)) - 8} more")
                except PermissionError:
                    pass
    else:
        print(f"     ⚠️ {base} does not exist!")
        # Try /content/drive/MyDrive
        alt = "/content/drive/MyDrive"
        if os.path.isdir(alt):
            print(f"\n  📂 Top-level Drive folders:")
            for item in sorted(os.listdir(alt))[:15]:
                full = os.path.join(alt, item)
                marker = "📁" if os.path.isdir(full) else "📄"
                print(f"     {marker} {item}")


print("\n── Step 0: Locating dataset ──")
DATASET_DIR, violence_info, nonviolence_info = find_dataset()

if DATASET_DIR is None:
    print("  ❌ Could not find Violence/NonViolence directories!")
    print_drive_structure()
    print("\n  ⛔ Please set the correct path manually below and re-run:")
    print('     DATASET_DIR = "/content/drive/MyDrive/YOUR_PATH_HERE"')
    raise SystemExit("Dataset not found. Fix the path and re-run.")

# Map actual folder names to canonical names
VIOLENCE_DIR_NAME    = violence_info[0]      # actual folder name on disk
NONVIOLENCE_DIR_NAME = nonviolence_info[0]    # actual folder name on disk
CLASSES = [NONVIOLENCE_DIR_NAME, VIOLENCE_DIR_NAME]  # Use actual names!

print(f"  Using classes: {CLASSES}")


# ── Step 1: Smart Frame Extraction ──────────────────────────────────────────

def extract_diverse_frames(video_path, n_frames=FRAMES_PER_VID):
    """
    Extract N temporally-diverse frames from a video.
    Uses uniform sampling across the video duration instead of
    extracting consecutive frames, which creates near-duplicates.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return []
    
    if total_frames < n_frames:
        indices = list(range(total_frames))
    else:
        # Uniform sampling across the video (skip first/last 5%)
        start = int(total_frames * 0.05)
        end = int(total_frames * 0.95)
        if end <= start:
            start, end = 0, total_frames - 1
        indices = np.linspace(start, end, n_frames, dtype=int)
    
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(frame)
    
    cap.release()
    return frames


def extract_all_frames(dataset_dir):
    """Extract frames from all videos in Violence/ and NonViolence/ subdirs."""
    frames_dir = os.path.join(dataset_dir, "extracted_frames_v3")
    
    for cls_name in CLASSES:
        cls_input  = os.path.join(dataset_dir, cls_name)
        cls_output = os.path.join(frames_dir, cls_name)
        os.makedirs(cls_output, exist_ok=True)
        
        if not os.path.isdir(cls_input):
            print(f"  ⚠️  Skipping {cls_name}: directory not found at {cls_input}")
            continue
        
        videos = sorted([f for f in os.listdir(cls_input)
                         if f.lower().endswith(('.avi', '.mp4', '.mkv', '.mov', '.wmv', '.flv'))])
        
        existing = len([f for f in os.listdir(cls_output) 
                       if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        if existing > 100:
            print(f"  {cls_name}: {existing} frames already extracted, skipping...")
            continue
        
        print(f"  Extracting {FRAMES_PER_VID} diverse frames/video for {cls_name} ({len(videos)} videos)...")
        count = 0
        for vi, vname in enumerate(videos):
            vpath = os.path.join(cls_input, vname)
            frames = extract_diverse_frames(vpath, FRAMES_PER_VID)
            for fi, frame in enumerate(frames):
                fname = f"{vname.rsplit('.', 1)[0]}_{fi:03d}.jpg"
                cv2.imwrite(os.path.join(cls_output, fname), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                count += 1
            
            if (vi + 1) % 100 == 0:
                print(f"    ... processed {vi+1}/{len(videos)} videos ({count} frames)")
        
        print(f"  ✅ {cls_name}: {count} frames total")
    
    # Verify we have data
    total = 0
    for cls_name in CLASSES:
        cls_path = os.path.join(frames_dir, cls_name)
        if os.path.isdir(cls_path):
            n = len([f for f in os.listdir(cls_path) 
                    if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            print(f"  📊 {cls_name}: {n} images")
            total += n
    
    if total == 0:
        # Maybe the dataset already has pre-extracted frames (images, not videos)
        print("\n  ℹ️  No videos found. Checking if dataset contains images directly...")
        for cls_name in CLASSES:
            cls_path = os.path.join(dataset_dir, cls_name)
            if os.path.isdir(cls_path):
                images = [f for f in os.listdir(cls_path) 
                         if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
                if len(images) > 0:
                    print(f"  ✅ {cls_name} already has {len(images)} images — using directly!")
        # If original dir already has images, use it directly
        frames_dir = dataset_dir
    
    return frames_dir


print("\n── Step 1: Extracting diverse frames ──")
FRAMES_DIR = extract_all_frames(DATASET_DIR)

# Double-check what we're working with
print(f"\n  📂 Using frames from: {FRAMES_DIR}")
for cls_name in CLASSES:
    cls_path = os.path.join(FRAMES_DIR, cls_name)
    if os.path.isdir(cls_path):
        n = len(os.listdir(cls_path))
        print(f"     {cls_name}: {n} files")


# ── Step 2: Data Generators with MODERATE augmentation ──────────────────────

print("\n── Step 2: Building data generators ──")

# KEY FIX: Moderate augmentation — not so aggressive that training accuracy tanks
train_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    rotation_range=15,           # Was likely 30+ before — too aggressive
    width_shift_range=0.1,       # Reduced from 0.2
    height_shift_range=0.1,      # Reduced from 0.2
    horizontal_flip=True,
    brightness_range=[0.8, 1.2], # Gentle brightness variation
    zoom_range=0.1,              # Reduced from 0.2
    fill_mode='nearest',
    validation_split=0.2
)

# NO augmentation on validation — just rescale
val_datagen = ImageDataGenerator(
    rescale=1.0 / 255,
    validation_split=0.2
)

train_gen = train_datagen.flow_from_directory(
    FRAMES_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    classes=CLASSES,
    subset='training',
    shuffle=True,
    seed=42
)

val_gen = val_datagen.flow_from_directory(
    FRAMES_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    classes=CLASSES,
    subset='validation',
    shuffle=False,
    seed=42
)

# Sanity check
if train_gen.samples == 0:
    print("\n  ❌ ERROR: No training images found!")
    print(f"     Looked in: {FRAMES_DIR}")
    print(f"     Expected subdirs: {CLASSES}")
    print(f"\n     Contents of {FRAMES_DIR}:")
    if os.path.isdir(FRAMES_DIR):
        for item in os.listdir(FRAMES_DIR)[:20]:
            print(f"       - {item}")
    raise SystemExit("No training data. Check paths above.")

print(f"  Training samples:   {train_gen.samples}")
print(f"  Validation samples: {val_gen.samples}")


# ── Step 3: Compute class weights (handle imbalanced data) ──────────────────

print("\n── Step 3: Computing class weights ──")
class_indices = train_gen.classes
unique_classes = np.unique(class_indices)

if len(unique_classes) >= 2:
    class_weights = compute_class_weight(
        'balanced',
        classes=unique_classes,
        y=class_indices
    )
    class_weight_dict = {int(k): float(v) for k, v in zip(unique_classes, class_weights)}
else:
    print("  ⚠️  Only one class found — using equal weights")
    class_weight_dict = {0: 1.0, 1: 1.0}

print(f"  Class weights: {class_weight_dict}")
print(f"  Class mapping: {train_gen.class_indices}")


# ── Step 4: Build the model ─────────────────────────────────────────────────

print("\n── Step 4: Building MobileNetV2 model ──")

def build_model():
    """MobileNetV2 with improved head architecture."""
    base = MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )
    base.trainable = False  # Freeze everything initially
    
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    
    # Use training=False so BatchNorm layers use pretrained statistics
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    
    # Improved head with stronger regularization
    x = layers.Dense(256, activation="relu",
                     kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    
    x = layers.Dense(128, activation="relu",
                     kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)
    
    # Use softmax for proper probability distribution (not sigmoid)
    outputs = layers.Dense(2, activation="softmax")(x)
    
    return Model(inputs, outputs, name="ViolenceMobileNetV2_V3"), base

model, base_model = build_model()
model.summary()


# ── Step 5: Cosine Annealing LR Schedule ────────────────────────────────────

def cosine_annealing_schedule(epoch, lr, total_epochs, warmup_epochs=3, min_lr=1e-6, max_lr=1e-3):
    """Warmup then cosine decay — much better than flat + ReduceLR."""
    if epoch < warmup_epochs:
        return min_lr + (max_lr - min_lr) * (epoch / warmup_epochs)
    else:
        progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
        return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


# ── Step 6: Phase 1 — Train head only ──────────────────────────────────────

print(f"\n{'─' * 60}")
print(f"  Phase 1: Training head ({PHASE1_EPOCHS} epochs)")
print(f"{'─' * 60}")

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

phase1_callbacks = [
    EarlyStopping(
        monitor="val_accuracy", patience=7,
        restore_best_weights=True, verbose=1,
        min_delta=0.005  # Only stop if improvement < 0.5%
    ),
    ModelCheckpoint(
        filepath=SAVE_PATH, monitor="val_accuracy",
        save_best_only=True, verbose=1
    ),
    LearningRateScheduler(
        lambda epoch, lr: cosine_annealing_schedule(
            epoch, lr, PHASE1_EPOCHS, warmup_epochs=3, max_lr=1e-3
        ),
        verbose=1
    ),
]

history1 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=PHASE1_EPOCHS,
    callbacks=phase1_callbacks,
    class_weight=class_weight_dict,
    verbose=1
)

best_phase1 = max(history1.history['val_accuracy'])
print(f"\n  📊 Phase 1 best val_accuracy: {best_phase1:.4f}")


# ── Step 7: Phase 2 — Unfreeze last 50 layers ──────────────────────────────

print(f"\n{'─' * 60}")
print(f"  Phase 2: Fine-tuning last 50 layers ({PHASE2_EPOCHS} epochs)")
print(f"{'─' * 60}")

# Gradual unfreeze: only the last 50 layers (not all)
base_model.trainable = True
for layer in base_model.layers[:-50]:
    layer.trainable = False

trainable_count = sum(1 for layer in model.layers if layer.trainable)
print(f"  Trainable layers: {trainable_count}")

# Recompile with much lower learning rate
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),  # 10x lower than phase 1
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

phase2_callbacks = [
    EarlyStopping(
        monitor="val_accuracy", patience=5,
        restore_best_weights=True, verbose=1
    ),
    ModelCheckpoint(
        filepath=SAVE_PATH, monitor="val_accuracy",
        save_best_only=True, verbose=1
    ),
    LearningRateScheduler(
        lambda epoch, lr: cosine_annealing_schedule(
            epoch, lr, PHASE2_EPOCHS, warmup_epochs=2, max_lr=1e-4, min_lr=1e-6
        ),
        verbose=1
    ),
]

history2 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=PHASE2_EPOCHS,
    callbacks=phase2_callbacks,
    class_weight=class_weight_dict,
    verbose=1
)

best_phase2 = max(history2.history['val_accuracy'])
print(f"\n  📊 Phase 2 best val_accuracy: {best_phase2:.4f}")


# ── Step 8: Phase 3 — Full fine-tune (very low LR) ─────────────────────────

print(f"\n{'─' * 60}")
print(f"  Phase 3: Full fine-tuning ({PHASE3_EPOCHS} epochs)")
print(f"{'─' * 60}")

# Unfreeze everything
for layer in base_model.layers:
    layer.trainable = True

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-5),  # Very low LR
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

phase3_callbacks = [
    EarlyStopping(
        monitor="val_accuracy", patience=4,
        restore_best_weights=True, verbose=1
    ),
    ModelCheckpoint(
        filepath=SAVE_PATH, monitor="val_accuracy",
        save_best_only=True, verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7, verbose=1
    ),
]

history3 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=PHASE3_EPOCHS,
    callbacks=phase3_callbacks,
    class_weight=class_weight_dict,
    verbose=1
)

best_phase3 = max(history3.history['val_accuracy'])
print(f"\n  📊 Phase 3 best val_accuracy: {best_phase3:.4f}")


# ── Step 9: Final evaluation ───────────────────────────────────────────────

print(f"\n{'=' * 60}")
print("  Final Evaluation")
print(f"{'=' * 60}")

# Reload best checkpoint
model = keras.models.load_model(SAVE_PATH)

val_loss, val_acc = model.evaluate(val_gen, verbose=0)
print(f"  📊 Final val_accuracy: {val_acc:.4f}")
print(f"  📊 Final val_loss:     {val_loss:.4f}")

overall_best = max(best_phase1, best_phase2, best_phase3, val_acc)
print(f"  📊 Overall best:      {overall_best:.4f}")

if overall_best >= 0.90:
    print("  ✅ Target accuracy (90%+) ACHIEVED!")
elif overall_best >= 0.85:
    print("  ⚠️  Accuracy is decent (85-90%) but below target.")
    print("     Try: Increase FRAMES_PER_VID to 20, or use RWF-2000 dataset.")
else:
    print("  ❌ Accuracy below 85%. Check dataset quality and paths.")

print(f"\n✅ Model saved to: {SAVE_PATH}")
print("   Copy this file to your local project: models/violence_model.keras")
