"""
Violence Detection V4 — Optimized High-Accuracy Training
=========================================================
Run this in Google Colab with GPU enabled.

Key improvements over V3:
  1. Pre-loads ALL frames into RAM (no per-batch disk I/O from Drive)
  2. tf.data pipeline with prefetch + cache (GPU never waits for CPU)
  3. GPU-accelerated augmentation via tf.image (not CPU ImageDataGenerator)
  4. Mixed precision training (float16) for ~2x speedup on T4/A100
  5. Larger batch size (64) for better GPU utilization
  6. Warmup + Cosine Annealing LR schedule
  7. Three-phase gradual unfreezing
  8. Proper class weighting

Expected: ~0.1-0.3s/step (vs 26s/step in V3)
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
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split
import math
import time

# ── Configuration ────────────────────────────────────────────────────────────
IMG_SIZE       = 128
BATCH_SIZE     = 64            # Doubled from 32 for better GPU utilization
FRAMES_PER_VID = 15
PHASE1_EPOCHS  = 25            # Head-only training
PHASE2_EPOCHS  = 15            # Unfreeze last 50 layers
PHASE3_EPOCHS  = 10            # Full fine-tune (very low LR)

# ── Enable Mixed Precision for ~2x speedup on T4/A100 ───────────────────────
policy = tf.keras.mixed_precision.Policy('mixed_float16')
tf.keras.mixed_precision.set_global_policy(policy)
print(f"Mixed precision policy: {policy.name}")
print(f"Compute dtype: {policy.compute_dtype}, Variable dtype: {policy.variable_dtype}")

# ── AUTO-DETECT DATASET PATH ────────────────────────────────────────────────
SEARCH_PATHS = [
    "/content/drive/MyDrive/CMS_Datasets/violence/real life violence situations/Real Life Violence Dataset",
    "/content/drive/MyDrive/CMS_Datasets/violence/Real Life Violence Dataset",
    "/content/drive/MyDrive/CMS_Datasets/violence/real life violence situations",
    "/content/drive/MyDrive/CMS_Datasets/violence",
    "/content/drive/MyDrive/CMS_Datasets/real life violence situations/Real Life Violence Dataset",
    "/content/drive/MyDrive/CMS_Datasets/Real Life Violence Dataset",
    "/content/drive/MyDrive/CMS_Datasets",
    "/content/drive/MyDrive",
    "/content",
]

SAVE_PATH = "/content/drive/MyDrive/CMS_Datasets/violence_model_v4.keras"

print("=" * 60)
print("  Violence Detection V4 — Optimized Training")
print("=" * 60)


# ── Step 0: Find the dataset ────────────────────────────────────────────────

def find_dataset():
    """Auto-detect the dataset directory."""
    violence_names    = {"violence", "violent", "fight", "fights"}
    nonviolence_names = {"nonviolence", "non-violence", "non_violence",
                         "nonviolent", "non-violent", "normal", "noviolence"}

    for search_root in SEARCH_PATHS:
        if not os.path.isdir(search_root):
            continue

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
                v_count = len(os.listdir(subdirs['Violence'][1]))
                nv_count = len(os.listdir(subdirs['NonViolence'][1]))
                if v_count > 0 and nv_count > 0:
                    print(f"  ✅ Found dataset at: {search_root}")
                    print(f"     Violence dir:    {subdirs['Violence'][0]} ({v_count} files)")
                    print(f"     NonViolence dir: {subdirs['NonViolence'][0]} ({nv_count} files)")
                    return search_root, subdirs["Violence"], subdirs["NonViolence"]
        except PermissionError:
            continue

        # Check one level deeper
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
        except PermissionError:
            continue

    return None, None, None


print("\n── Step 0: Locating dataset ──")
DATASET_DIR, violence_info, nonviolence_info = find_dataset()

if DATASET_DIR is None:
    print("  ❌ Could not find Violence/NonViolence directories!")
    raise SystemExit("Dataset not found. Fix the path and re-run.")

VIOLENCE_DIR_NAME    = violence_info[0]
NONVIOLENCE_DIR_NAME = nonviolence_info[0]
CLASSES = [NONVIOLENCE_DIR_NAME, VIOLENCE_DIR_NAME]
print(f"  Using classes: {CLASSES}")


# ── Step 1: Smart Frame Extraction ──────────────────────────────────────────

def extract_diverse_frames(video_path, n_frames=FRAMES_PER_VID):
    """Extract N temporally-diverse frames from a video."""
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
    
    # Verify
    total = 0
    for cls_name in CLASSES:
        cls_path = os.path.join(frames_dir, cls_name)
        if os.path.isdir(cls_path):
            n = len([f for f in os.listdir(cls_path) 
                    if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
            print(f"  📊 {cls_name}: {n} images")
            total += n
    
    if total == 0:
        print("\n  ℹ️  No videos found. Checking if dataset contains images directly...")
        for cls_name in CLASSES:
            cls_path = os.path.join(dataset_dir, cls_name)
            if os.path.isdir(cls_path):
                images = [f for f in os.listdir(cls_path) 
                         if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
                if len(images) > 0:
                    print(f"  ✅ {cls_name} already has {len(images)} images — using directly!")
        frames_dir = dataset_dir
    
    return frames_dir


print("\n── Step 1: Extracting diverse frames ──")
FRAMES_DIR = extract_all_frames(DATASET_DIR)

print(f"\n  📂 Using frames from: {FRAMES_DIR}")
for cls_name in CLASSES:
    cls_path = os.path.join(FRAMES_DIR, cls_name)
    if os.path.isdir(cls_path):
        n = len(os.listdir(cls_path))
        print(f"     {cls_name}: {n} files")


# ── Step 2: PRE-LOAD ALL IMAGES INTO RAM ────────────────────────────────────
# This is the KEY optimization. Instead of reading from Drive on every batch,
# we read everything once and cache it in memory.

print("\n── Step 2: Loading ALL images into RAM (one-time Drive read) ──")

def load_all_images_to_ram(frames_dir, classes):
    """
    Load all images into numpy arrays in RAM.
    ~18K images × 128×128×3 × uint8 = ~900 MB — fits in Colab RAM.
    """
    images = []
    labels = []
    
    for cls_idx, cls_name in enumerate(classes):
        cls_path = os.path.join(frames_dir, cls_name)
        if not os.path.isdir(cls_path):
            print(f"  ⚠️  Directory not found: {cls_path}")
            continue
        
        files = sorted([f for f in os.listdir(cls_path) 
                        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
        
        print(f"  Loading {cls_name}: {len(files)} images...", end=" ", flush=True)
        t0 = time.time()
        
        loaded = 0
        for fname in files:
            fpath = os.path.join(cls_path, fname)
            img = cv2.imread(fpath)
            if img is None:
                continue
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            images.append(img)
            labels.append(cls_idx)
            loaded += 1
        
        elapsed = time.time() - t0
        print(f"✅ ({loaded} loaded in {elapsed:.1f}s)")
    
    X = np.array(images, dtype=np.uint8)  # Keep as uint8 to save RAM
    y = np.array(labels, dtype=np.int32)
    
    print(f"\n  📊 Total: {len(X)} images loaded")
    print(f"  📊 RAM usage: ~{X.nbytes / 1e6:.0f} MB")
    print(f"  📊 Class distribution: {dict(zip(*np.unique(y, return_counts=True)))}")
    
    return X, y

X_all, y_all = load_all_images_to_ram(FRAMES_DIR, CLASSES)

if len(X_all) == 0:
    raise SystemExit("❌ No images loaded! Check your dataset path.")


# ── Step 3: Train/Val Split ─────────────────────────────────────────────────

print("\n── Step 3: Splitting data ──")

X_train, X_val, y_train, y_val = train_test_split(
    X_all, y_all, test_size=0.2, random_state=42, stratify=y_all
)

print(f"  Training:   {len(X_train)} images")
print(f"  Validation: {len(X_val)} images")

# Free the original arrays to save RAM
del X_all, y_all


# ── Step 4: Build tf.data Pipelines with GPU Augmentation ───────────────────

print("\n── Step 4: Building tf.data pipelines ──")

def gpu_augment(image, label):
    """
    Augmentation on GPU via tf.image — much faster than CPU ImageDataGenerator.
    Applied only during training. Uses only standard tf.image ops for compatibility.
    """
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=0.15)
    image = tf.image.random_contrast(image, lower=0.85, upper=1.15)
    image = tf.image.random_saturation(image, lower=0.85, upper=1.15)
    
    # Random zoom via crop-and-resize (simulates zoom + slight rotation effect)
    # This is much more compatible than affine_transform
    crop_frac = tf.random.uniform([], 0.85, 1.0)
    crop_size = tf.cast(tf.cast(IMG_SIZE, tf.float32) * crop_frac, tf.int32)
    image = tf.image.random_crop(
        tf.image.resize(image, [IMG_SIZE + 20, IMG_SIZE + 20]),
        size=[IMG_SIZE, IMG_SIZE, 3]
    )
    
    image = tf.clip_by_value(image, 0.0, 1.0)
    return image, label


def preprocess(image, label):
    """Normalize uint8 image to float32 [0, 1]."""
    image = tf.cast(image, tf.float32) / 255.0
    label = tf.one_hot(label, depth=2)
    return image, label


def make_dataset(X, y, training=False):
    """Create an optimized tf.data pipeline."""
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    
    if training:
        ds = ds.shuffle(buffer_size=len(X), seed=42)
    
    ds = ds.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    
    if training:
        ds = ds.map(gpu_augment, num_parallel_calls=tf.data.AUTOTUNE)
    
    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    
    # Cache AFTER batching for validation (constant data)
    if not training:
        ds = ds.cache()
    
    return ds

train_ds = make_dataset(X_train, y_train, training=True)
val_ds   = make_dataset(X_val, y_val, training=False)

# Quick benchmark
print("  Benchmarking pipeline speed...")
t0 = time.time()
for batch in train_ds.take(10):
    pass
t_per_batch = (time.time() - t0) / 10
print(f"  ⚡ Pipeline speed: {t_per_batch*1000:.0f}ms per batch (vs ~26,000ms in V3)")


# ── Step 5: Compute class weights ───────────────────────────────────────────

print("\n── Step 5: Computing class weights ──")
unique_classes = np.unique(y_train)

if len(unique_classes) >= 2:
    class_weights = compute_class_weight('balanced', classes=unique_classes, y=y_train)
    class_weight_dict = {int(k): float(v) for k, v in zip(unique_classes, class_weights)}
else:
    class_weight_dict = {0: 1.0, 1: 1.0}

print(f"  Class weights: {class_weight_dict}")

# Compute steps
STEPS_PER_EPOCH = len(X_train) // BATCH_SIZE
VAL_STEPS = len(X_val) // BATCH_SIZE
print(f"  Steps/epoch: {STEPS_PER_EPOCH} (was 461 in V3)")
print(f"  Val steps:   {VAL_STEPS}")


# ── Step 6: Build the model ─────────────────────────────────────────────────

print("\n── Step 6: Building MobileNetV2 model ──")

def build_model():
    """MobileNetV2 with improved head architecture + mixed precision."""
    base = MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )
    base.trainable = False
    
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    
    x = layers.Dense(256, activation="relu",
                     kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.3)(x)
    
    x = layers.Dense(128, activation="relu",
                     kernel_regularizer=keras.regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)
    
    # float32 output for numerical stability with mixed precision
    x = layers.Dense(2)(x)
    outputs = layers.Activation('softmax', dtype='float32')(x)
    
    return Model(inputs, outputs, name="ViolenceMobileNetV2_V4"), base

model, base_model = build_model()
model.summary()


# ── Step 7: Cosine Annealing LR Schedule ────────────────────────────────────

def cosine_annealing_schedule(epoch, lr, total_epochs, warmup_epochs=3, min_lr=1e-6, max_lr=1e-3):
    """Warmup then cosine decay."""
    if epoch < warmup_epochs:
        return min_lr + (max_lr - min_lr) * (epoch / warmup_epochs)
    else:
        progress = (epoch - warmup_epochs) / max(total_epochs - warmup_epochs, 1)
        return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


# ── Step 8: Phase 1 — Train head only ──────────────────────────────────────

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
        min_delta=0.005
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

t_start = time.time()
history1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=PHASE1_EPOCHS,
    callbacks=phase1_callbacks,
    class_weight=class_weight_dict,
    verbose=1
)
phase1_time = time.time() - t_start

best_phase1 = max(history1.history['val_accuracy'])
print(f"\n  📊 Phase 1 best val_accuracy: {best_phase1:.4f}")
print(f"  ⏱️  Phase 1 took: {phase1_time/60:.1f} minutes")


# ── Step 9: Phase 2 — Unfreeze last 50 layers ──────────────────────────────

print(f"\n{'─' * 60}")
print(f"  Phase 2: Fine-tuning last 50 layers ({PHASE2_EPOCHS} epochs)")
print(f"{'─' * 60}")

base_model.trainable = True
for layer in base_model.layers[:-50]:
    layer.trainable = False

trainable_count = sum(1 for layer in model.layers if layer.trainable)
print(f"  Trainable layers: {trainable_count}")

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-4),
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

t_start = time.time()
history2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=PHASE2_EPOCHS,
    callbacks=phase2_callbacks,
    class_weight=class_weight_dict,
    verbose=1
)
phase2_time = time.time() - t_start

best_phase2 = max(history2.history['val_accuracy'])
print(f"\n  📊 Phase 2 best val_accuracy: {best_phase2:.4f}")
print(f"  ⏱️  Phase 2 took: {phase2_time/60:.1f} minutes")


# ── Step 10: Phase 3 — Full fine-tune ──────────────────────────────────────

print(f"\n{'─' * 60}")
print(f"  Phase 3: Full fine-tuning ({PHASE3_EPOCHS} epochs)")
print(f"{'─' * 60}")

for layer in base_model.layers:
    layer.trainable = True

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-5),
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

t_start = time.time()
history3 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=PHASE3_EPOCHS,
    callbacks=phase3_callbacks,
    class_weight=class_weight_dict,
    verbose=1
)
phase3_time = time.time() - t_start

best_phase3 = max(history3.history['val_accuracy'])
print(f"\n  📊 Phase 3 best val_accuracy: {best_phase3:.4f}")
print(f"  ⏱️  Phase 3 took: {phase3_time/60:.1f} minutes")


# ── Step 11: Final evaluation ───────────────────────────────────────────────

print(f"\n{'=' * 60}")
print("  Final Evaluation")
print(f"{'=' * 60}")

# Reload best checkpoint
model = keras.models.load_model(SAVE_PATH)

val_loss, val_acc = model.evaluate(val_ds, verbose=0)
print(f"  📊 Final val_accuracy: {val_acc:.4f}")
print(f"  📊 Final val_loss:     {val_loss:.4f}")

overall_best = max(best_phase1, best_phase2, best_phase3, val_acc)
total_time = phase1_time + phase2_time + phase3_time
print(f"  📊 Overall best:       {overall_best:.4f}")
print(f"  ⏱️  Total training time: {total_time/60:.1f} minutes")

if overall_best >= 0.90:
    print("  ✅ Target accuracy (90%+) ACHIEVED!")
elif overall_best >= 0.85:
    print("  ⚠️  Accuracy is decent (85-90%) but below target.")
    print("     Try: Increase FRAMES_PER_VID to 20, or use RWF-2000 dataset.")
else:
    print("  ❌ Accuracy below 85%. Check dataset quality and paths.")

print(f"\n✅ Model saved to: {SAVE_PATH}")
print("   Copy this file to your local project: models/violence_model.keras")

# ── Also save as V3 path for backward compatibility ──────────────────────────
V3_SAVE_PATH = "/content/drive/MyDrive/CMS_Datasets/violence_model_v3.keras"
try:
    model.save(V3_SAVE_PATH)
    print(f"   Also saved to: {V3_SAVE_PATH} (backward compatibility)")
except Exception as e:
    print(f"   ⚠️ Could not save to V3 path: {e}")
