# One container: the Starlette API and the static interface. There is no database and no Node build.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 BIOAGE_DATA_DIR=/data BIOAGE_RUNS_DIR=/runs

WORKDIR /app
COPY pyproject.toml README.md requirements.txt ./
COPY bioage ./bioage
RUN pip install -r requirements.txt && pip install --no-deps .

RUN useradd --create-home --uid 10001 bioage && mkdir -p /data /runs && chown bioage /data /runs
USER bioage
VOLUME ["/data", "/runs"]
EXPOSE 8000

# The app has no login, so it only listens on the container's interface; compose publishes it on 127.0.0.1 only.
CMD ["python", "-m", "bioage", "serve", "--host", "0.0.0.0", "--port", "8000", "--allow-remote"]
