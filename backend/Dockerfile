# Back-end image: FastAPI back end, daily/hourly updater, FinRAG/XBRL, portfolio/risk engine, and LangGraph agents.
# Built from the project root: docker build -f backend/Dockerfile -t <dockerhub-user>/swe402-backend:latest .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/huggingface \
    TOKENIZERS_PARALLELISM=false

# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU build of PyTorch first, then pinned runtime requirements (excluding notebook-only plotting packages)
COPY requirements.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 \
 && grep -vE "^(torch|matplotlib|seaborn|ipykernel|nbformat)==" requirements.txt > /tmp/requirements.txt \
 && pip install -r /tmp/requirements.txt

# Bake the RAG embedding model into the image so containers start offline without runtime downloads
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5', device='cpu')"

COPY backend/ backend/
COPY pit_data/ pit_data/
COPY ops/ ops/
COPY factor_platform/ factor_platform/
COPY data_pipeline/ data_pipeline/
COPY rag/ rag/
COPY research/ research/
COPY portfolio/ portfolio/
COPY agents/ agents/
COPY models/ models/
COPY data/ data/

EXPOSE 8000
CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
