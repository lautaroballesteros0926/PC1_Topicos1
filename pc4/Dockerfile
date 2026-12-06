# CC-0F4 PC4 y PC5 - entorno unico: recuperador C del parcial (e5 + FAISS + BM25 + Cross-Encoder),
# herramienta risk.compute_signal, controlador de la PC3 y Qwen2.5-0.5B local en CPU.
# Mismo patron que los Dockerfile de la PC1, la PC2 y el parcial; tambien ejecuta la PC3 (baseline A).

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/user/.cache/huggingface

WORKDIR /workspace/repo

COPY requirements.txt /tmp/requirements.txt


# 1. PyTorch (CPU), la misma version registrada por la PC3

RUN python -m pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu


# 2. Dependencias

RUN python -m pip install --no-cache-dir -r /tmp/requirements.txt


# 3. Verificar librerias principales

RUN python -c "import torch, transformers, jsonschema, pandas, sklearn, scipy, sentence_transformers, faiss, rank_bm25, pydantic; \
print('torch=', torch.__version__); \
print('transformers=', transformers.__version__); \
print('sentence-transformers=', sentence_transformers.__version__); \
print('faiss=', faiss.__version__); \
print('Import check: OK')"


# 4. Verificar consistencia de dependencias

RUN python -m pip check


# 5. Usuario no privilegiado

RUN useradd --create-home --uid 1000 user \
    && mkdir -p /workspace/repo /home/user/.cache/huggingface \
    && chown -R 1000:1000 /workspace/repo /home/user

USER 1000:1000

EXPOSE 8888

CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--ServerApp.root_dir=/workspace/repo"]
