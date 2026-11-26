# InvoSmart ai-service for Google Cloud Run (or any container host).
#
# Deployed from GitHub by Cloud Run (Dockerfile build): memory 2 GiB, 1 CPU,
# max 1 instance, settings AI_SERVICE_TOKEN + AI_DATABASE_URL. Step by step:
# DEPLOYMENT.md (step 3) in the InvoSmart repository.
#
# Rules + learned layouts + Gemini (optional). The trained layout model
# (models/kie, PyTorch) is NOT included: too large for a small instance.
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    KIE_DISABLE=1 \
    OCR_ENGINE=rapid \
    # One thread per OCR model: Cloud Run's 1 CPU, and less memory.
    OMP_NUM_THREADS=1

# libgl/libglib: OpenCV's runtime needs (headless build); no Tesseract.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-deploy.txt .
RUN pip install -r requirements-deploy.txt

COPY app ./app
COPY kie/__init__.py kie/schema.py ./kie/
COPY models/classification_clf.joblib models/classification_report.json ./models/

# Fail the build, not the first request, if the classifier or OCR cannot load.
RUN python -c "from app import main; main.get_model(); from app import ocr; ocr._rapid_engine()"

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

# Cloud Run sets PORT (8080 by default).
CMD exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1
