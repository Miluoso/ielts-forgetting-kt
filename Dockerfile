FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    EVIDENCE_DB_PATH=/data/evidence.sqlite3

WORKDIR /app

COPY requirements-server.txt ./requirements-server.txt
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements-server.txt

COPY server ./server

RUN useradd --system --uid 10001 --create-home app \
    && mkdir -p /data \
    && chown -R app:app /data

USER app

EXPOSE 8765

CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8765"]
