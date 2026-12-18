# Independent Microsoft Qlib Research Engine container (Python 3.11)
# Isolates pyqlib + pandas 2.x + mlflow from the main AlphaPulse API container (Python 3.12 + pandas 3.1 + torch).
# Build from project root:
#   docker build -f qlib_engine/Dockerfile -t alphapulse-qlib-engine:latest .
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ALPHAPULSE_ROOT=/app \
    QLIB_DATA_ROOT=/data/qlib

# Build tools for Qlib Cython extensions + OpenMP runtime for LightGBM
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        gcc \
        g++ \
        libgomp1 \
        git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY qlib_engine/requirements.qlib.txt /tmp/requirements.qlib.txt

# Pre-install Cython & NumPy before pyqlib so C-extensions compile cleanly if no wheel matches
RUN pip install --upgrade pip setuptools wheel \
 && pip install "numpy>=1.26.4,<2.2" "cython>=3.0.0" \
 && pip install -r /tmp/requirements.qlib.txt

# Copy engine package, PIT Lakehouse bridge, and legacy backtest module
COPY qlib_engine/ qlib_engine/
COPY pit_data/ pit_data/
COPY ops/ ops/
COPY portfolio/ portfolio/
COPY models/ models/

RUN mkdir -p /data/qlib/us_data /data/qlib/mlruns /data/qlib/jobs /data/qlib/benchmarks

EXPOSE 8001

HEALTHCHECK --interval=15s --timeout=10s --start-period=30s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8001/health', timeout=5)"

CMD ["uvicorn", "qlib_engine.server:app", "--host", "0.0.0.0", "--port", "8001"]
