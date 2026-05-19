"""
Convert Keras Violence Model → PyTorch (.pt)
=============================================
Run this in Google Colab (where TensorFlow IS available).

This script uses knowledge distillation:
  1. Loads your trained violence_model.keras (TF)
  2. Uses your real dataset to generate soft labels from the TF model
  3. Trains the exact PyTorch MobileNetV2 architecture used locally
  4. Saves violence_model.pt → download to models/ folder

After running, download violence_model.pt and place it in:
  cms_project/models/violence_model.pt
"""

import os
import cv2
import time
import numpy as np
import math

# ── Step 0: Mount Drive and find model ──────────────────────────────────────

from google.colab import drive
drive.mount('/content/drive')

# Paths to search for the trained keras model
KERAS_PATHS = [
    "/content/drive/MyDrive/CMS_Datasets/violence_model_v4.keras",
    "/content/drive/MyDrive/CMS_Datasets/violence_model_v3.keras",
    "/content/drive/MyDrive/CMS_Datasets/violence_model.keras",
]

KERAS_MODEL_PATH = None
for p in KERAS_PATHS:
    if os.path.exists(p):
        KERAS_MODEL_PATH = p
        break

if KERAS_MODEL_PATH is None:
    print("❌ Could not find trained .keras model!")
    print("   Searched:", KERAS_PATHS)
    raise SystemExit("Place your violence_model.keras in Google Drive first.")

print(f"✅ Found Keras model: {KERAS_MODEL_PATH}")
print(f"   Size: {os.path.getsize(KERAS_MODEL_PATH) / 1e6:.1f} MB")

PT_SAVE_PATH = "/content/drive/MyDrive/CMS_Datasets/violence_model.pt"

# ── Step 1: Load TF model (teacher) ─────────────────────────────────────────

print("\n── Step 1: Loading TensorFlow model (teacher) ──")
import tensorflow as tf
teacher = tf.keras.models.load_model(KERAS_MODEL_PATH)
teacher.summary()
print("✅ TF teacher model loaded.")


# ── Step 2: Find and load dataset ───────────────────────────────────────────

print("\n── Step 2: Loading dataset ──")

IMG_SIZE = 128
CLASSES = ["NonViolence", "Violence"]

SEARCH_PATHS = [
    "/content/drive/MyDrive/CMS_Datasets/violence/real life violence situations/Real Life Violence Dataset",
    "/content/drive/MyDrive/CMS_Datasets/violence/Real Life Violence Dataset",
    "/content/drive/MyDrive/CMS_Datasets/violence/real life violence situations",
    "/content/drive/MyDrive/CMS_Datasets/violence",
    "/content/drive/MyDrive/CMS_Datasets/Real Life Violence Dataset",
    "/content/drive/MyDrive/CMS_Datasets",
]

def find_dataset():
    """Find Violence/NonViolence directories."""
    violence_names    = {"violence", "violent", "fight", "fights"}
    nonviolence_names = {"nonviolence", "non-violence", "non_violence",
                         "nonviolent", "non-violent", "normal", "noviolence"}

    for search_root in SEARCH_PATHS:
        if not os.path.isdir(search_root):
            continue
        for root_dir in [search_root] + [os.path.join(search_root, d)
                                          for d in os.listdir(search_root)
                                          if os.path.isdir(os.path.join(search_root, d))]:
            if not os.path.isdir(root_dir):
                continue
            subdirs = {}
            try:
                for name in os.listdir(root_dir):
                    full = os.path.join(root_dir, name)
                    if not os.path.isdir(full):
                        continue
                    lower = name.lower().strip()
                    if lower in violence_names:
                        subdirs["Violence"] = (name, full)
                    elif lower in nonviolence_names:
                        subdirs["NonViolence"] = (name, full)
                if "Violence" in subdirs and "NonViolence" in subdirs:
                    return root_dir, subdirs
            except PermissionError:
                continue
    return None, None

DATASET_DIR, subdirs = find_dataset()

# Also check for extracted frames from previous training
FRAMES_DIR = None
if DATASET_DIR:
    possible_frames = os.path.join(DATASET_DIR, "extracted_frames_v3")
    if os.path.isdir(possible_frames):
        FRAMES_DIR = possible_frames
        print(f"  ✅ Found pre-extracted frames: {FRAMES_DIR}")
    else:
        FRAMES_DIR = DATASET_DIR
        print(f"  ✅ Using dataset directory: {DATASET_DIR}")
else:
    print("  ❌ Dataset not found!")
    raise SystemExit("Fix dataset path.")

# Detect actual class directory names
actual_classes = []
for name in os.listdir(FRAMES_DIR):
    full = os.path.join(FRAMES_DIR, name)
    if os.path.isdir(full):
        actual_classes.append(name)

# Sort so NonViolence=0, Violence=1
actual_classes = sorted(actual_classes, key=lambda x: x.lower().startswith("v"))
print(f"  Classes found: {actual_classes}")
CLASSES = actual_classes


# ── Step 3: Load images and generate teacher predictions ────────────────────

print("\n── Step 3: Loading images + generating teacher soft labels ──")

def load_images(frames_dir, classes, max_per_class=5000):
    """Load images into RAM."""
    images, labels = [], []
    for cls_idx, cls_name in enumerate(classes):
        cls_path = os.path.join(frames_dir, cls_name)
        if not os.path.isdir(cls_path):
            continue
        files = sorted([f for f in os.listdir(cls_path)
                        if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])[:max_per_class]
        print(f"  Loading {cls_name}: {len(files)} images...", end=" ", flush=True)
        t0 = time.time()
        for fname in files:
            img = cv2.imread(os.path.join(cls_path, fname))
            if img is None:
                continue
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            images.append(img)
            labels.append(cls_idx)
        print(f"✅ ({time.time()-t0:.1f}s)")
    return np.array(images, dtype=np.uint8), np.array(labels, dtype=np.int32)

X_all, y_all = load_images(FRAMES_DIR, CLASSES)
print(f"\n  Total images: {len(X_all)}")

# Generate soft labels from teacher
print("  Generating teacher predictions (soft labels)...")
X_float = X_all.astype(np.float32) / 255.0

# Predict in batches to avoid OOM
BATCH = 128
teacher_preds = []
for i in range(0, len(X_float), BATCH):
    batch = X_float[i:i+BATCH]
    preds = teacher.predict(batch, verbose=0)
    teacher_preds.append(preds)
    if (i // BATCH) % 20 == 0:
        print(f"    Batch {i//BATCH + 1}/{math.ceil(len(X_float)/BATCH)}")

soft_labels = np.concatenate(teacher_preds, axis=0)
print(f"  ✅ Generated {len(soft_labels)} soft label vectors")
print(f"  Sample soft label: {soft_labels[0]} (hard={y_all[0]})")

# Check teacher accuracy on this data
teacher_acc = np.mean(np.argmax(soft_labels, axis=1) == y_all)
print(f"  📊 Teacher accuracy on dataset: {teacher_acc:.4f}")


# ── Step 4: Build PyTorch student model ─────────────────────────────────────

print("\n── Step 4: Building PyTorch student model ──")

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

NUM_CLASSES = 2

def build_pt_model():
    """
    EXACT same architecture as _build_pt_model() in violence_detection.py.
    This must match so the saved .pt can be loaded locally.
    """
    base = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)

    # Freeze base
    for p in base.parameters():
        p.requires_grad = False

    in_features = base.classifier[1].in_features  # 1280
    base.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, NUM_CLASSES),
        nn.Sigmoid(),
    )
    return base

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"  Device: {device}")

student = build_pt_model().to(device)
print(f"  ✅ Student model built (classifier params: "
      f"{sum(p.numel() for p in student.classifier.parameters()):,})")


# ── Step 5: Train student via knowledge distillation ────────────────────────

print("\n── Step 5: Knowledge distillation training ──")

# Prepare data: PyTorch expects (N, C, H, W)
X_pt = torch.tensor(X_float.transpose(0, 3, 1, 2), dtype=torch.float32)
soft_labels_t = torch.tensor(soft_labels, dtype=torch.float32)
hard_labels_t = torch.tensor(y_all, dtype=torch.long)

# Train/val split (80/20)
n = len(X_pt)
perm = torch.randperm(n)
split = int(n * 0.8)

train_ds = TensorDataset(X_pt[perm[:split]], soft_labels_t[perm[:split]], hard_labels_t[perm[:split]])
val_ds   = TensorDataset(X_pt[perm[split:]], soft_labels_t[perm[split:]], hard_labels_t[perm[split:]])

train_ld = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=2, pin_memory=True)
val_ld   = DataLoader(val_ds,   batch_size=64, num_workers=2, pin_memory=True)

print(f"  Training:   {len(train_ds)} samples")
print(f"  Validation: {len(val_ds)} samples")

# Loss: mix of KL-divergence (from teacher) + CrossEntropy (hard labels)
TEMPERATURE = 3.0
ALPHA = 0.7  # weight for distillation loss

kl_loss_fn = nn.KLDivLoss(reduction='batchmean')
ce_loss_fn = nn.CrossEntropyLoss()

def distillation_loss(student_logits, teacher_probs, hard_labels, T=TEMPERATURE, alpha=ALPHA):
    """Combined knowledge distillation + hard label loss."""
    # Soft targets from teacher (already softmax'd)
    teacher_soft = torch.pow(teacher_probs, 1.0/T)
    teacher_soft = teacher_soft / teacher_soft.sum(dim=1, keepdim=True)

    # Student log-softmax at temperature
    student_log_soft = torch.log_softmax(student_logits / T, dim=1)

    # KL divergence loss (scaled by T^2 as per Hinton et al.)
    kd = kl_loss_fn(student_log_soft, teacher_soft) * (T * T)

    # Standard cross-entropy with hard labels
    ce = ce_loss_fn(student_logits, hard_labels)

    return alpha * kd + (1 - alpha) * ce


# Phase 1: Train classifier head only (base frozen)
EPOCHS_PHASE1 = 30
EPOCHS_PHASE2 = 20

optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, student.parameters()),
    lr=1e-3, weight_decay=1e-4
)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS_PHASE1, eta_min=1e-6)

best_val_acc = 0.0
patience_cnt = 0
patience_max = 8

print(f"\n  ── Phase 1: Head-only training ({EPOCHS_PHASE1} epochs) ──")

for epoch in range(EPOCHS_PHASE1):
    student.train()
    train_loss = 0
    for xb, sb, hb in train_ld:
        xb, sb, hb = xb.to(device), sb.to(device), hb.to(device)
        optimizer.zero_grad()
        logits = student(xb)
        loss = distillation_loss(logits, sb, hb)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
    scheduler.step()

    # Validation
    student.eval()
    correct = total = 0
    with torch.no_grad():
        for xb, sb, hb in val_ld:
            xb, hb = xb.to(device), hb.to(device)
            preds = student(xb).argmax(1)
            correct += (preds == hb).sum().item()
            total += len(hb)

    val_acc = correct / max(total, 1)
    avg_loss = train_loss / len(train_ld)

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(student.state_dict(), PT_SAVE_PATH)
        patience_cnt = 0
        marker = " ✓ (saved)"
    else:
        patience_cnt += 1
        marker = ""

    if (epoch + 1) % 3 == 0 or marker:
        print(f"    Epoch {epoch+1:2d}/{EPOCHS_PHASE1}: "
              f"loss={avg_loss:.4f}  val_acc={val_acc:.4f}{marker}")

    if patience_cnt >= patience_max:
        print(f"    EarlyStopping at epoch {epoch+1}")
        break

print(f"\n  📊 Phase 1 best val_acc: {best_val_acc:.4f}")


# Phase 2: Fine-tune last layers of backbone + head
print(f"\n  ── Phase 2: Fine-tuning backbone ({EPOCHS_PHASE2} epochs) ──")

# Unfreeze last few inverted residual blocks
for name, param in student.named_parameters():
    if "features.17" in name or "features.18" in name or "classifier" in name:
        param.requires_grad = True

trainable = sum(p.numel() for p in student.parameters() if p.requires_grad)
print(f"  Trainable params now: {trainable:,}")

# Reload best checkpoint from phase 1
student.load_state_dict(torch.load(PT_SAVE_PATH, map_location=device))

optimizer2 = torch.optim.Adam(
    filter(lambda p: p.requires_grad, student.parameters()),
    lr=1e-4, weight_decay=1e-4
)
scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer2, T_max=EPOCHS_PHASE2, eta_min=1e-7)

patience_cnt = 0

for epoch in range(EPOCHS_PHASE2):
    student.train()
    train_loss = 0
    for xb, sb, hb in train_ld:
        xb, sb, hb = xb.to(device), sb.to(device), hb.to(device)
        optimizer2.zero_grad()
        logits = student(xb)
        loss = distillation_loss(logits, sb, hb)
        loss.backward()
        optimizer2.step()
        train_loss += loss.item()
    scheduler2.step()

    student.eval()
    correct = total = 0
    with torch.no_grad():
        for xb, sb, hb in val_ld:
            xb, hb = xb.to(device), hb.to(device)
            preds = student(xb).argmax(1)
            correct += (preds == hb).sum().item()
            total += len(hb)

    val_acc = correct / max(total, 1)
    avg_loss = train_loss / len(train_ld)

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(student.state_dict(), PT_SAVE_PATH)
        patience_cnt = 0
        marker = " ✓ (saved)"
    else:
        patience_cnt += 1
        marker = ""

    if (epoch + 1) % 3 == 0 or marker:
        print(f"    Epoch {epoch+1:2d}/{EPOCHS_PHASE2}: "
              f"loss={avg_loss:.4f}  val_acc={val_acc:.4f}{marker}")

    if patience_cnt >= 6:
        print(f"    EarlyStopping at epoch {epoch+1}")
        break

print(f"\n  📊 Phase 2 best val_acc: {best_val_acc:.4f}")


# ── Step 6: Final verification ──────────────────────────────────────────────

print("\n── Step 6: Final verification ──")

# Reload best model
student.load_state_dict(torch.load(PT_SAVE_PATH, map_location=device))
student.eval()

# Full validation
correct = total = 0
with torch.no_grad():
    for xb, sb, hb in val_ld:
        xb, hb = xb.to(device), hb.to(device)
        preds = student(xb).argmax(1)
        correct += (preds == hb).sum().item()
        total += len(hb)

final_acc = correct / max(total, 1)

print(f"  📊 Final PyTorch model val_accuracy: {final_acc:.4f}")
print(f"  📊 Teacher (TF) accuracy:            {teacher_acc:.4f}")
print(f"  📊 Model file size: {os.path.getsize(PT_SAVE_PATH)/1e6:.1f} MB")

if final_acc >= 0.85:
    print("  ✅ Conversion successful! Model ready for local deployment.")
elif final_acc >= 0.75:
    print("  ⚠️  Decent accuracy. May improve with more epochs.")
else:
    print("  ❌ Low accuracy. Check dataset paths and re-run.")

print(f"\n{'=' * 60}")
print(f"  violence_model.pt saved to: {PT_SAVE_PATH}")
print(f"  Download it and place in: cms_project/models/violence_model.pt")
print(f"{'=' * 60}")

# Also save to /content for easy download
import shutil
shutil.copy(PT_SAVE_PATH, "/content/violence_model.pt")
print(f"\n  📥 Also copied to /content/violence_model.pt for easy download.")
