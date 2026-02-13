from __future__ import annotations

import os
from datetime import timedelta

import pendulum
from airflow.operators.bash import BashOperator
from airflow.operators.empty import EmptyOperator

from airflow import DAG

DEFAULT_ARGS = {
    "owner": "truthtrace",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=3),
}


def _env_int(name: str, default: int) -> int:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_str(name: str, default: str) -> str:
    raw = (os.getenv(name) or "").strip()
    return raw or default


INGEST_MAX_ENTRIES = _env_int("INGEST_MAX_ENTRIES", 50)
ML_DAYS = _env_int("ML_DAYS", 45)
ML_LIMIT = _env_int("ML_LIMIT", 30000)
ML_OUT_DIR = _env_str("ML_OUT_DIR", "/app/ingestor/ml_artifacts")


with DAG(
    dag_id="truthtrace_ingest_15m",
    default_args=DEFAULT_ARGS,
    description="Continuous Israel feed ingestion + post-run health checks.",
    start_date=pendulum.datetime(2026, 2, 1, tz="UTC"),
    schedule="*/15 * * * *",
    catchup=False,
    max_active_runs=1,
    tags=["truthtrace", "ingestion", "ops"],
) as ingest_dag:
    ingest = BashOperator(
        task_id="ingest_rss",
        bash_command=(
            "set -euo pipefail; "
            "export PYTHONPATH=/app; "
            f"python -u /app/ingestor/main.py --max-entries-per-source {INGEST_MAX_ENTRIES}"
        ),
        execution_timeout=timedelta(minutes=20),
    )

    check_pipeline = BashOperator(
        task_id="check_pipeline_health",
        bash_command=(
            "set -euo pipefail; "
            "bash /app/scripts/check_pipeline_health.sh http://api:8000"
        ),
        execution_timeout=timedelta(minutes=5),
    )

    check_sources = BashOperator(
        task_id="check_source_health",
        bash_command=(
            "set -euo pipefail; "
            "bash /app/scripts/check_source_health.sh http://api:8000"
        ),
        execution_timeout=timedelta(minutes=5),
    )

    ingest >> [check_pipeline, check_sources]


with DAG(
    dag_id="truthtrace_ml_daily_prep",
    default_args=DEFAULT_ARGS,
    description="Daily benchmark export and tone backfill refresh.",
    start_date=pendulum.datetime(2026, 2, 1, tz="UTC"),
    schedule="30 2 * * *",
    catchup=False,
    max_active_runs=1,
    tags=["truthtrace", "ml", "maintenance"],
) as ml_dag:
    start = EmptyOperator(task_id="start")

    benchmark = BashOperator(
        task_id="benchmark_export",
        bash_command=(
            "set -euo pipefail; "
            "export PYTHONPATH=/app; "
            f"python -m ingestor.ml.benchmark --days {ML_DAYS} "
            f"--limit {ML_LIMIT} --out-dir {ML_OUT_DIR}"
        ),
        execution_timeout=timedelta(minutes=20),
    )

    backfill = BashOperator(
        task_id="backfill_tone",
        bash_command=(
            "set -euo pipefail; "
            "export PYTHONPATH=/app; "
            f"python -m ingestor.ml.backfill_tone --days {ML_DAYS} --limit {ML_LIMIT}"
        ),
        execution_timeout=timedelta(minutes=20),
    )

    end = EmptyOperator(task_id="end")

    start >> benchmark >> backfill >> end
