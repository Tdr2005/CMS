# ──────────────────────────────────────────────────────────────
# Crime Monitoring System (CMS) – Docker Image
# ──────────────────────────────────────────────────────────────
FROM python:3.10-slim

LABEL maintainer="CMS Team"
LABEL description="Real-time Crime Monitoring System"

# System deps (OpenCV needs these)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxrender1 \
    libxext6 \
    ffmpeg \
    v4l-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements first (layer cache)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project
COPY . .

# Create directories
RUN mkdir -p models logs data/weapons data/violence data/faces

# Expose Flask port
EXPOSE 5000

# Default command
CMD ["python", "cms.py"]
