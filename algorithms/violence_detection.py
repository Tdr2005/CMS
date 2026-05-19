"""
Algorithm 3 – Violence Detection using MobileNetV2
Exact: image 128×128, sigmoid, non-trainable base layers,
categorical_crossentropy + adam + accuracy,
EarlyStopping + ModelCheckpoint, train on frames, save model.

Falls back to a PyTorch MobileNetV2 implementation when TensorFlow
is not available (e.g. Python 3.13+).
"""

import os
import logging
import numpy as np
import cv2
import pickle

logger = logging.getLogger("ViolenceDetector")

IMG_SIZE        = 128
MODEL_SAVE_PATH = "models/violence_model.keras"
PT_SAVE_PATH    = "models/violence_model.pt"
CLASSES         = ["NonViolence", "Violence"]
NUM_CLASSES     = len(CLASSES)

# Detect TensorFlow availability once at import
try:
    import tensorflow as tf
    TF_AVAILABLE = True
    logger.info("[ViolenceDetector] TensorFlow available.")
except (ImportError, OSError):
    TF_AVAILABLE = False
    logger.warning("[ViolenceDetector] TensorFlow not available -> using PyTorch MobileNetV2.")

# Detect PyTorch availability
try:
    import torch as _torch_test
    PT_AVAILABLE = True
except (ImportError, OSError) as _pt_e:
    PT_AVAILABLE = False
    logger.warning(f"[ViolenceDetector] PyTorch not available: {_pt_e}")


# ──────────────────────────────────────────────────────────────────────────────
# Synthetic Data Generator  (Algorithm 1-B)
# ──────────────────────────────────────────────────────────────────────────────

def _generate_synthetic_frames(n_per_class: int = 200):
    """
    Algorithm 1-B: Generate synthetic training frames.
    Violence: red/orange dominant. NonViolence: blue/green dominant.
    Applies Algorithm 1-B augmentation: brightness, rotate, flip.
    """
    from algorithms.preprocess import preprocess_violence_frames

    X, y = [], []
    for cls_idx in range(NUM_CLASSES):
        for i in range(n_per_class):
            frame = np.zeros((128, 128, 3), dtype=np.uint8)
            if cls_idx == 1:   # Violence
                frame[:, :, 2] = np.random.randint(160, 255, (128, 128), dtype=np.uint8)
                frame[:, :, 1] = np.random.randint(0,   100, (128, 128), dtype=np.uint8)
                frame[:, :, 0] = np.random.randint(0,    60, (128, 128), dtype=np.uint8)
            else:              # NonViolence
                frame[:, :, 0] = np.random.randint(100, 255, (128, 128), dtype=np.uint8)
                frame[:, :, 1] = np.random.randint(50,  150, (128, 128), dtype=np.uint8)
                frame[:, :, 2] = np.random.randint(0,    80, (128, 128), dtype=np.uint8)

            # Algorithm 1-B augmentation
            augmented = preprocess_violence_frames([frame], augment=True)
            for aug_frame in augmented[:3]:
                X.append(aug_frame.astype(np.float32) / 255.0)
                y.append(cls_idx)

    X = np.array(X)
    y = np.array(y)
    idx = np.random.permutation(len(X))
    return X[idx], y[idx]


# ══════════════════════════════════════════════════════════════════════════════
#  BRANCH A – TensorFlow / Keras
# ══════════════════════════════════════════════════════════════════════════════

def build_tf_model():
    """Algorithm 3 exact: MobileNetV2 128×128, sigmoid, non-trainable base."""
    from tensorflow.keras import layers, Model
    from tensorflow.keras.applications import MobileNetV2

    base = MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )
    base.trainable = False   # Algorithm 3: non-trainable

    inputs = tf.keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(NUM_CLASSES, activation="sigmoid")(x)  # Algorithm 3: sigmoid

    return Model(inputs, outputs, name="ViolenceMobileNetV2")


def train_tf_model(epochs=25, batch_size=32, log_callback=None) -> str:
    """Algorithm 3 – TF training path."""
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
    from tensorflow.keras.utils import to_categorical

    def _log(m):
        logger.info(m)
        if log_callback: log_callback(m)

    _log("[Algorithm 3][TF] Step 1: Generating frames via Algorithm 1-B...")
    X, y = _generate_synthetic_frames(n_per_class=150)
    y_cat = to_categorical(y, num_classes=NUM_CLASSES)

    _log("[Algorithm 3][TF] Step 2: Building MobileNetV2 (128×128, sigmoid)...")
    model = build_tf_model()

    # Algorithm 3: categorical_crossentropy + adam + accuracy
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    os.makedirs("models", exist_ok=True)
    _log("[Algorithm 3][TF] Step 3: EarlyStopping + ModelCheckpoint...")
    callbacks = [
        EarlyStopping(monitor="val_accuracy", patience=5,
                      restore_best_weights=True, verbose=0),
        ModelCheckpoint(filepath=MODEL_SAVE_PATH, monitor="val_accuracy",
                        save_best_only=True, verbose=0),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=0),
    ]

    split = int(len(X) * 0.85)
    _log(f"[Algorithm 3][TF] Step 4: Training epochs={epochs}...")
    model.fit(X[:split], y_cat[:split],
              validation_data=(X[split:], y_cat[split:]),
              epochs=epochs, batch_size=batch_size,
              callbacks=callbacks, verbose=0)

    # Fine-tune
    _log("[Algorithm 3][TF] Fine-tuning last 30 MobileNetV2 layers...")
    for layer in model.get_layer("mobilenetv2_1.00_128").layers[-30:]:
        layer.trainable = True
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    model.fit(X[:split], y_cat[:split],
              validation_data=(X[split:], y_cat[split:]),
              epochs=10, batch_size=batch_size,
              callbacks=callbacks, verbose=0)

    model.save(MODEL_SAVE_PATH)
    _log(f"[Algorithm 3][TF] Saved → {MODEL_SAVE_PATH}")
    return MODEL_SAVE_PATH


# ══════════════════════════════════════════════════════════════════════════════
#  BRANCH B – PyTorch MobileNetV2  (fallback when TF unavailable)
# ══════════════════════════════════════════════════════════════════════════════

def _build_pt_model():
    """PyTorch MobileNetV2 mirror of Algorithm 3 structure."""
    import torch
    import torch.nn as nn
    from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

    base = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)

    # Freeze base (Algorithm 3: non-trainable)
    for p in base.parameters():
        p.requires_grad = False

    # Replace classifier (sigmoid + softmax equivalent)
    in_features = base.classifier[1].in_features
    base.classifier = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, NUM_CLASSES),
        nn.Sigmoid(),          # Algorithm 3: sigmoid
    )
    return base


def train_pt_model(epochs=25, batch_size=32, log_callback=None) -> str:
    """Algorithm 3 – PyTorch training path with equivalent callbacks."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    def _log(m):
        logger.info(m)
        if log_callback: log_callback(m)

    _log("[Algorithm 3][PT] Step 1: Generating frames via Algorithm 1-B...")
    X, y = _generate_synthetic_frames(n_per_class=150)

    # PyTorch expects (N, C, H, W)
    X_t = torch.tensor(X.transpose(0, 3, 1, 2), dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)

    split = int(len(X_t) * 0.85)
    train_ds = TensorDataset(X_t[:split], y_t[:split])
    val_ds   = TensorDataset(X_t[split:], y_t[split:])
    train_ld = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_ld   = DataLoader(val_ds,   batch_size=batch_size)

    _log("[Algorithm 3][PT] Step 2: Building PyTorch MobileNetV2 (sigmoid)...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = _build_pt_model().to(device)

    # Algorithm 3: categorical_crossentropy ≡ CrossEntropyLoss, adam
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-3
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)

    best_val_acc = 0.0
    patience_cnt = 0
    patience_max = 5   # Algorithm 3: EarlyStopping patience=5

    _log(f"[Algorithm 3][PT] Step 4: Training epochs={epochs}...")
    for epoch in range(epochs):
        model.train()
        for xb, yb in train_ld:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        # Validation
        model.eval()
        correct = total = 0
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_ld:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                val_loss += criterion(out, yb).item()
                correct  += (out.argmax(1) == yb).sum().item()
                total    += len(yb)

        val_acc = correct / max(total, 1)
        scheduler.step(val_loss)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            os.makedirs("models", exist_ok=True)
            torch.save(model.state_dict(), PT_SAVE_PATH)
            _log(f"  Epoch {epoch+1}: val_acc={val_acc:.3f} ✓ (checkpoint)")
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= patience_max:
                _log(f"  EarlyStopping at epoch {epoch+1}")
                break

    # Fine-tune last layers
    _log("[Algorithm 3][PT] Fine-tuning last layers at lr=1e-5...")
    for name, p in model.named_parameters():
        if "features.17" in name or "features.18" in name or "classifier" in name:
            p.requires_grad = True
    optimizer2 = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-5)
    for epoch in range(10):
        model.train()
        for xb, yb in train_ld:
            xb, yb = xb.to(device), yb.to(device)
            optimizer2.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer2.step()

    torch.save(model.state_dict(), PT_SAVE_PATH)
    _log(f"[Algorithm 3][PT] Saved → {PT_SAVE_PATH}")
    return PT_SAVE_PATH


# ══════════════════════════════════════════════════════════════════════════════
#  Unified Training Entry
# ══════════════════════════════════════════════════════════════════════════════

def train_violence_model(epochs=25, batch_size=32, log_callback=None) -> str:
    if TF_AVAILABLE:
        return train_tf_model(epochs, batch_size, log_callback)
    else:
        return train_pt_model(epochs, batch_size, log_callback)


# ══════════════════════════════════════════════════════════════════════════════
#  Detector Class  (auto-selects TF or PT model)
# ══════════════════════════════════════════════════════════════════════════════

class ViolenceDetector:
    """Real-time MobileNetV2 violence detector (TF or PyTorch backend)."""

    def __init__(self, threshold: float = 0.55):
        self.threshold = threshold
        self.model     = None
        self.device    = None
        self.backend   = None    # "tf" | "pt" | None
        self.ready     = False
        self._load()

    def _load(self):
        if TF_AVAILABLE and os.path.exists(MODEL_SAVE_PATH):
            self._load_tf()
        elif PT_AVAILABLE and os.path.exists(PT_SAVE_PATH):
            self._load_pt()
        elif TF_AVAILABLE:
            self._load_tf_untrained()
        elif PT_AVAILABLE:
            self._load_pt_untrained()
        else:
            logger.error("[ViolenceDetector] Neither TensorFlow nor PyTorch available. "
                         "Violence detection disabled.")
            self.ready = False

    def _load_tf(self):
        try:
            self.model   = tf.keras.models.load_model(MODEL_SAVE_PATH)
            self.backend = "tf"
            self.ready   = True
            logger.info(f"[ViolenceDetector][TF] Loaded: {MODEL_SAVE_PATH}")
        except Exception as e:
            logger.error(f"[ViolenceDetector][TF] {e}")

    def _load_tf_untrained(self):
        try:
            self.model = build_tf_model()
            self.model.compile(optimizer="adam", loss="categorical_crossentropy",
                               metrics=["accuracy"])
            self.backend = "tf"
            self.ready   = True
            logger.info("[ViolenceDetector][TF] Untrained model initialised.")
        except Exception as e:
            logger.error(f"[ViolenceDetector][TF] Init failed: {e}")

    def _load_pt(self):
        import torch
        try:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model  = _build_pt_model().to(self.device)
            self.model.load_state_dict(
                torch.load(PT_SAVE_PATH, map_location=self.device, weights_only=True)
            )
            self.model.eval()
            self.backend = "pt"
            self.ready   = True
            logger.info(f"[ViolenceDetector][PT] Loaded: {PT_SAVE_PATH}")
        except Exception as e:
            logger.error(f"[ViolenceDetector][PT] {e}")

    def _load_pt_untrained(self):
        import torch
        try:
            self.device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model   = _build_pt_model().to(self.device)
            self.model.eval()
            self.backend = "pt"
            self.ready   = True
            logger.info("[ViolenceDetector][PT] Untrained model initialised (fallback).")
        except Exception as e:
            logger.error(f"[ViolenceDetector][PT] Init failed: {e}")

    def predict(self, frame: np.ndarray) -> dict:
        """
        Predict violence from a 128×128 BGR frame.
        Returns: {label, confidence, is_violent, backend}
        """
        if not self.ready or self.model is None:
            return {"label": "Unknown", "confidence": 0.0, "is_violent": False, "backend": None}

        img = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        try:
            if self.backend == "tf":
                inp   = np.expand_dims(img, 0)
                preds = self.model.predict(inp, verbose=0)[0]
            else:
                import torch
                inp   = torch.tensor(img.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    raw = self.model(inp).cpu().numpy()[0]
                
                # raw contains sigmoid outputs in [0, 1]
                # Normalize them to sum to 1 for relative probabilities
                if raw.sum() > 0:
                    preds = raw / raw.sum()
                else:
                    preds = np.array([0.5, 0.5])

            cls_idx   = int(np.argmax(preds))
            conf      = float(preds[cls_idx])
            label     = CLASSES[cls_idx]
            is_violent = (cls_idx == 1 and conf >= self.threshold)
            return {
                "label": label, "confidence": round(conf, 3),
                "is_violent": is_violent, "backend": self.backend
            }
        except Exception as e:
            logger.error(f"[ViolenceDetector] Predict error: {e}")
            return {"label": "Error", "confidence": 0.0, "is_violent": False, "backend": self.backend}
