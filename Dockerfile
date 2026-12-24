# Hugging Face Spaces deployment for the FastAPI application.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7860

WORKDIR /app

# Install dependencies before copying source to improve build-layer caching.
COPY requirements.txt ./requirements.txt
RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir -r requirements.txt

# Copy only the runtime application and its required assets.
RUN useradd --create-home --uid 10001 appuser

COPY --chown=appuser:appuser app.py ./app.py
COPY --chown=appuser:appuser supervised_engine ./supervised_engine
COPY --chown=appuser:appuser data ./data
COPY --chown=appuser:appuser templates ./templates
COPY --chown=appuser:appuser static ./static

USER appuser
EXPOSE 7860

# Hugging Face Spaces expects the application to listen on 0.0.0.0:7860.
CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port ${PORT:-7860}"]
