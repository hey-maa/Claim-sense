# ClaimSense API image (FastAPI + LangGraph). Deployed on Render as a Docker web service.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

# 1) dependencies only: cached as long as pyproject/uv.lock don't change
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-default-groups --no-install-project

# 2) the app itself + bundled policies and sample cases
COPY src ./src
COPY data ./data
RUN uv sync --locked --no-default-groups

# run as an unprivileged user
RUN useradd --create-home app && chown -R app /app
USER app

ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
# Render injects $PORT
CMD ["sh", "-c", "uvicorn claimsense.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
