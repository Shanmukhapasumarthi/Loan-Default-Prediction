# syntax=docker/dockerfile:1
# ---------------------------------------------------------------------------
# LoanWise — API image
#
# The model is trained at build time so the image is self-contained and starts
# instantly. For a real deployment you would instead pull a versioned bundle
# from object storage at boot (see TRAIN_AT_BUILD below) so that shipping a
# code fix does not silently retrain and change every decision the bank makes.
# ---------------------------------------------------------------------------
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ---------------------------------------------------------------------------
FROM base AS app

COPY config/ ./config/
COPY src/ ./src/
COPY api/ ./api/
COPY dashboard/ ./dashboard/
COPY tests/ ./tests/
COPY .streamlit/ ./.streamlit/

# train once during the build; set to 0 to ship an empty image and mount a bundle
ARG TRAIN_AT_BUILD=1
RUN if [ "$TRAIN_AT_BUILD" = "1" ]; then \
        python -m src.pipeline --no-tune --rows 15000 ; \
    fi

RUN useradd --create-home --uid 10001 loanwise \
    && chown -R loanwise:loanwise /app
USER loanwise

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
