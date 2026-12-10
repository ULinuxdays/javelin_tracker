# syntax=docker/dockerfile:1.7
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update \
    && apt-get install --yes --no-install-recommends \
        build-essential \
        libfreetype6-dev \
        libjpeg62-turbo-dev \
        libpng-dev \
        zlib1g-dev \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md requirements.txt CITATION.cff ./
COPY javelin_tracker ./javelin_tracker
COPY config ./config
COPY demo ./demo
COPY scripts/docker-entrypoint.sh ./scripts/docker-entrypoint.sh

# Hypercorn 0.18.0 fails to send WSGI headers for empty responses such as 304.
RUN python -m pip install --upgrade pip \
    && sed 's/^opencv-python>=.*/opencv-python-headless==4.11.0.86/' requirements.txt > /tmp/javelin-requirements.txt \
    && python -m pip install . -r /tmp/javelin-requirements.txt 'hypercorn==0.17.3'

RUN groupadd --system throws && useradd --system --gid throws --home /app throws
RUN chown -R throws:throws /app

USER throws

ENTRYPOINT ["/app/scripts/docker-entrypoint.sh"]
CMD ["sh", "-c", "exec hypercorn --config config/hypercorn.toml --bind 0.0.0.0:${PORT:-8000} javelin_tracker.webapp:app"]
