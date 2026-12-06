FROM python:3.13-slim

WORKDIR /app

ENV PYTHONUNBUFFERED=1
ENV HF_HOME=/app/model_cache
ENV OLLAMA_HOST=http://host.docker.internal:11434

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY rag_engine.py .
COPY rag_api.py .
COPY vector_store/ ./vector_store/

EXPOSE 8000

CMD ["uvicorn", "rag_api:app", "--host", "0.0.0.0", "--port", "8000"]
