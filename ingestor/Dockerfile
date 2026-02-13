FROM python:3.11-slim
WORKDIR /app
COPY ingestor/requirements.txt /app/requirements.txt
COPY ingestor/requirements-ml.txt /app/requirements-ml.txt
RUN pip install --no-cache-dir -r /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements-ml.txt
COPY ingestor /app/ingestor
CMD ["python", "-u", "/app/ingestor/main.py"]
