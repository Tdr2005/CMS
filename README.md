# Crime Monitoring System (CMS) Pro

> Real-time AI-powered surveillance system using YOLOv5, MobileNetV2, and LBPH Facial Recognition with a live Flask dashboard.

---

## Project Structure

```
cms_project/
├── cms.py                        # Flask application + all API routes
├── camera.py                     # Threaded camera capture
├── inference.py                  # Parallel detection pipeline runner
├── database.py                   # SQLite DB layer (suspects, alerts, detections)
├── algorithms/
│   ├── preprocess.py             # Algorithm 1 – pre-processing pipeline
│   ├── weapon_detection.py       # Algorithm 2 – YOLOv5 weapon detector
│   ├── violence_detection.py     # Algorithm 3 – MobileNetV2 violence detector
│   ├── face_recognition_module.py# Algorithm 4 – Haar + LBPH face recognizer
│   └── alert_engine.py           # Algorithm 5 – multi-condition alert logic
├── templates/
│   └── dashboard.html            # Dark-theme real-time dashboard
├── static/
│   ├── css/style.css             # Premium dark UI styles
│   └── js/dashboard.js           # Real-time polling & UI logic
├── models/                       # Trained model files (auto-generated)
├── data/                         # Training data directories
├── logs/                         # Application logs
├── requirements.txt
└── Dockerfile
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Application
```bash
cd cms_project
python cms.py
```

### 3. Open Dashboard
```
http://localhost:5000
```

---

## Algorithms Implemented

| Algorithm | Module | Description |
|-----------|--------|-------------|
| **Algorithm 1** | `algorithms/preprocess.py` | Pre-process images/videos: rescale, rotate, flip, brightness |
| **Algorithm 2** | `algorithms/weapon_detection.py` | YOLOv5s fine-tuning with SGD, YAML config, batch=16, epochs=30 |
| **Algorithm 3** | `algorithms/violence_detection.py` | MobileNetV2 (128×128, sigmoid, crossentropy+adam, EarlyStopping) |
| **Algorithm 4** | `algorithms/face_recognition_module.py` | Haar Cascade + LBPH, grayscale, unique ID labelling |
| **Algorithm 5** | `algorithms/alert_engine.py` | WD/FD/Fl/ABD/IPETO → Danger/Caution/Warning/Observe |

---

## Alert Logic (Algorithm 5)

| Condition | Alert Level |
|-----------|-------------|
| Weapon + Violence + Suspect | **DANGER** |
| Weapon + Suspect face | **DANGER** |
| Weapon + Violence + Crowd | **DANGER** |
| Violence + Suspect | **CAUTION** |
| Weapon + Unknown face | **CAUTION** |
| Suspect spotted (no weapon) | **WARNING** |
| Abnormal crowd behaviour | **WARNING** |
| Law Enforcer present | **OBSERVE** |
| No threat indicators | **OBSERVE** |

---

## API Endpoints

| Method | Route | Description |
|--------|-------|-------------|
| GET | `/` | Dashboard UI |
| GET | `/video_feed` | MJPEG live stream |
| GET | `/api/status` | Real-time detection status |
| GET | `/api/alerts` | Alert history (DB) |
| GET | `/api/alerts/stats` | Alert statistics |
| GET | `/api/suspects` | All registered persons |
| POST | `/api/suspects/add` | Register new suspect/law enforcer |
| DELETE | `/api/suspects/delete/<id>` | Remove person |
| POST | `/api/train/<model>` | Start training (weapon/violence/face/all) |
| GET | `/api/train/status` | Training progress |
| GET | `/api/train/jobs` | Training job history |

---

## Training Models

From the dashboard click **Train All** or individual model buttons.
Via API:
```bash
curl -X POST http://localhost:5000/api/train/all
```

---

## Docker Deployment

```bash
docker build -t cms-pro .
docker run --rm -p 5000:5000 --device /dev/video0 cms-pro
```

---

## Data Flow

```
Camera / RTSP
     │
     ▼
Algorithm 1 – Pre-processing
  (rescale, rotate, flip, brightness, CLAHE)
     │
     ├──────────────────────────┐
     ▼                          ▼
Algorithm 2              Algorithm 3
YOLOv5 Weapon        MobileNetV2 Violence
  Detection              Detection
     │                          │
     └──────────┬───────────────┘
                │
                ▼
         Algorithm 4
    Haar + LBPH Face Recognition
                │
                ▼
         Algorithm 5
    Alert Engine (WD/FD/Fl/ABD/IPETO)
                │
                ▼
     Danger | Caution | Warning | Observe
                │
         ┌──────┴──────┐
         ▼             ▼
      SQLite DB     Flask Dashboard
    (persistent)   (real-time stream)
```
