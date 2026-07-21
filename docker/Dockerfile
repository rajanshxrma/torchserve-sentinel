# Multi-stage build: compile the venv in a full-ish builder stage, then copy
# only the venv + application code into a slim runtime image. Trained model
# weights are deliberately NOT baked into the image (see the VOLUME below) --
# they're mounted at run time, which keeps the image small and lets a new
# model version be swapped in without a rebuild.

FROM python:3.11-slim AS builder

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY pyproject.toml README.md ./
COPY src/ ./src/

# IMPORTANT: on Linux, plain `pip install torch` resolves a CUDA build and
# drags in the full nvidia-* wheel set (well over 1GB) even though this
# image only ever runs on CPU. Installing torch from the CPU wheel index
# first pins the CPU-only build; the rest of the project's dependencies are
# then installed normally (and are unaffected by the index override, since
# pip only consults --extra-index-url for packages not already satisfied).
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir .

# ---------------------------------------------------------------------------

FROM python:3.11-slim AS runtime

RUN useradd --create-home --uid 1000 sentinel
WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY src/ ./src/

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    MODELS_ROOT=/app/models

VOLUME ["/app/models"]

USER sentinel
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "torchserve_sentinel.api:app", "--host", "0.0.0.0", "--port", "8000"]
