# STAGE 1: builder
FROM python:3.11-slim AS builder
WORKDIR /app
RUN pip install uv
RUN uv venv /app/.venv
COPY requirements.txt .
RUN sed -i 's/^xgboost==/xgboost-cpu==/' requirements.txt
RUN uv pip install --python /app/.venv -r requirements.txt

# STAGE 2: runtime
FROM python:3.11-slim AS runtime
ENV PYTHONUNBUFFERED=1
ENV PATH="/app/.venv/bin:$PATH"
WORKDIR /app
RUN useradd -m appuser
COPY --from=builder /app/.venv /app/.venv
COPY src/ /app/src/
RUN mkdir -p /app/artifacts /app/data && chown appuser:appuser /app /app/artifacts /app/data
USER appuser
CMD ["python", "src/train.py"]
