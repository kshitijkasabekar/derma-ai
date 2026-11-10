FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src:/app \
    PORT=7860 \
    SKINAI_MODEL=efficientnet_b0 \
    ADVICE_PROVIDER=gemini \
    PIP_DEFAULT_TIMEOUT=1000 \
    PIP_RETRIES=10

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./

# Install CPU torch first (smaller than the default ~800MB CUDA wheel from PyPI).
# Then install the rest; already-satisfied torch/torchvision pins are skipped.
RUN pip install --upgrade pip \
    && pip install --no-cache-dir \
        torch==2.4.1 torchvision==0.19.1 \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml ./
COPY src ./src
COPY app ./app
COPY configs ./configs
COPY knowledge_base ./knowledge_base
COPY scripts ./scripts
COPY data/splits ./data/splits
COPY data/ood_non_skin ./data/ood_non_skin

# Weights and uncertainty policies are expected at runtime (volume or download).
# Example:
#   python scripts/download_weights.py --url ... --sha256 ...
#   mount artifacts/uncertainty and artifacts/advice_index

EXPOSE 7860
CMD ["python", "-m", "app.main"]
