FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/documind/.cache/huggingface

WORKDIR /app

COPY requirements.txt .
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements.txt \
    && groupadd --system documind \
    && useradd --system --gid documind --create-home documind \
    && mkdir -p /app/data/uploads /app/data/chroma /app/database \
    && chown -R documind:documind /app /home/documind

COPY --chown=documind:documind backend ./backend
COPY --chown=documind:documind frontend ./frontend
COPY --chown=documind:documind evaluation ./evaluation
COPY --chown=documind:documind scripts ./scripts

USER documind
EXPOSE 10000

CMD ["sh", "-c", "uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-10000}"]
