# syntax=docker/dockerfile:1
# Multi-stage: builder installs deps + trains demo models; runtime stays slim.

FROM python:3.11-slim AS builder
WORKDIR /build
COPY pyproject.toml README.md ./
COPY app ./app
COPY model ./model
COPY data ./data
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir . \
 && python model/train.py --output /build/model/artifacts \
      --dataset /build/data/datacenter_workload_300s.csv

FROM python:3.11-slim AS runtime
WORKDIR /srv/nebula
ENV PYTHONUNBUFFERED=1 \
    MODEL_ARTIFACTS_DIR=/srv/nebula/model/artifacts \
    RETRAIN_DATASET_PATH=/srv/nebula/data/datacenter_workload_300s.csv
RUN groupadd --system nebula && useradd --system --gid nebula nebula
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY --from=builder /build/app ./app
COPY --from=builder /build/model ./model
COPY --from=builder /build/data ./data
RUN chown -R nebula:nebula /srv/nebula/model
USER nebula
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
