# Demo image: Streamlit app on port 8501 (CPU only).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/app/.hf
WORKDIR /app

# CPU build of PyTorch first (much smaller than the default CUDA wheel)
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
# Build processed data if missing, cache the baseline pipeline, and pre-download the
# encoder of any trained joint model so the container starts without network access.
RUN python data/scripts/download.py && python -m src.preprocessing > /dev/null \
 && python -c "from src.inference import ABSAPipeline as P; [P(d) for d in ('laptops','restaurants')]"

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--browser.gatherUsageStats=false"]
