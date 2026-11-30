FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY requirements.txt ./
COPY studio/requirements.txt studio/requirements.txt
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.8.0 torchvision==0.23.0 \
    && python -m pip install --no-cache-dir -r studio/requirements.txt \
    && python -m pip check

RUN groupadd --gid 10001 annodesk \
    && useradd --uid 10001 --gid 10001 --create-home annodesk \
    && install -d -o annodesk -g annodesk /var/lib/annodesk /opt/annodesk/models \
    && install -o annodesk -g annodesk -m 0644 /dev/null /var/lib/annodesk/.initialized \
    && install -o annodesk -g annodesk -m 0644 /dev/null /opt/annodesk/models/.initialized

COPY annodesk_detector annodesk_detector
COPY studio studio
COPY scripts scripts
COPY demo demo
COPY --chown=10001:10001 models /seed

ENV HF_HUB_DISABLE_XET=1 \
    HF_HOME=/opt/annodesk/models/.cache \
    ANNODESK_MODELS=/opt/annodesk/models \
    ANNODESK_DATA=/var/lib/annodesk \
    ANNODESK_PRELOAD_MODELS=1 \
    OMP_NUM_THREADS=4 \
    MKL_NUM_THREADS=4

USER 10001:10001
EXPOSE 8000

ENTRYPOINT ["python", "-m", "studio.container"]
CMD ["python", "-m", "uvicorn", "studio.app:app", "--host", "0.0.0.0", "--port", "8000"]
