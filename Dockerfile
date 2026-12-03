# Demo image. CPU only; the model is downloaded at build time so the container starts ready.
#   docker build -t kv-cache-lab .
#   docker run -p 8501:8501 kv-cache-lab
FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 KVC_DEVICE=cpu HF_HOME=/app/.hf

COPY requirements.txt .
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY . .
RUN python -c "from src.inference import load_model; load_model()"

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
