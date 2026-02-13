FROM apache/airflow:2.10.3-python3.11

USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl \
    && rm -rf /var/lib/apt/lists/*

USER airflow
COPY ingestor/requirements.txt /tmp/requirements-ingestor.txt
RUN pip install --no-cache-dir -r /tmp/requirements-ingestor.txt
