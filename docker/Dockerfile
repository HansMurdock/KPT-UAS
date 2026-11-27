# Multi-purpose HPC Render Farm Image (Mode 1: OpenMPI/mpi4py + Mode 2: FastAPI/Worker)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NUMBA_CACHE_DIR=/tmp/numba_cache

# Install OpenMPI & system libraries required for mpi4py and Pillow
RUN apt-get update && apt-get install -y --no-install-recommends \
    openmpi-bin \
    libopenmpi-dev \
    build-essential \
    libjpeg62-turbo-dev \
    zlib1g-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

COPY scenes /app/scenes
COPY src /app/src
COPY benchmarks /app/benchmarks

RUN mkdir -p /app/storage/checkpoints /app/storage/outputs /app/results /tmp/numba_cache

EXPOSE 8000

CMD ["uvicorn", "src.cluster.master:app", "--host", "0.0.0.0", "--port", "8000"]
