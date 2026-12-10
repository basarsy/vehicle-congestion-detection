FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Shared libraries required by OpenCV
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only PyTorch keeps the image ~1.5 GB smaller than the default CUDA build
COPY requirements.txt .
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY congestion.py congestion_detection.py yolov8n.pt ./

RUN useradd --create-home appuser && mkdir /data && chown appuser /data
USER appuser

# Work in the mounted folder: relative paths resolve there, and models passed
# by name (e.g. --model yolov8s.pt) are downloaded there and reused next run
WORKDIR /data

# No display inside a container; mount videos at /data
ENTRYPOINT ["python", "/app/congestion_detection.py", "--model", "/app/yolov8n.pt", "--no-display"]
CMD ["/data/input.mp4", "-o", "/data/output.mp4"]
