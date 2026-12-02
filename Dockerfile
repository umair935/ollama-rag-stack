FROM python:3.13-slim

RUN useradd --create-home --uid 10001 rag && mkdir /data && chown rag /data
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY rag/ rag/

USER rag
ENV PORT=8000 RAG_DB=/data/rag.db PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["python", "-m", "rag"]
