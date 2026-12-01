# Central server (elytron, x86_64). Build from the repo root:
#   docker compose -f deploy/central/docker-compose.yml build
FROM python:3.12-slim-bookworm

WORKDIR /app
COPY pyproject.toml ./
COPY src/ ./src/
RUN pip install --no-cache-dir ".[central]"

ENV PYTHONUNBUFFERED=1 \
    MOTHRACAMS_PORT=8087 \
    MOTHRACAMS_DATA_DIR=/data

CMD ["python", "-m", "mothracams.central.app"]
