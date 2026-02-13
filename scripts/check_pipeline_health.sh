#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${1:-http://127.0.0.1:8000}"
STRICT="${STRICT:-0}"
MIN_SUCCESS_RATE="${MIN_SUCCESS_RATE:-70}"
MAX_AVG_ANOMALIES="${MAX_AVG_ANOMALIES:-25}"

payload="$(curl -fsS -4 "${BASE_URL}/ops/summary?days=7&run_limit=5&anomaly_limit=5" || true)"
if [[ -z "${payload}" ]]; then
  echo "could not reach ${BASE_URL}"
  exit 1
fi

PAYLOAD="${payload}" STRICT="${STRICT}" MIN_SUCCESS_RATE="${MIN_SUCCESS_RATE}" MAX_AVG_ANOMALIES="${MAX_AVG_ANOMALIES}" python3 - <<'PY'
import json
import os
import sys

payload = json.loads(os.environ["PAYLOAD"])
if not payload.get("available"):
    print("ops data unavailable:", payload.get("error"))
    sys.exit(1)

latest = payload.get("latest_run") or {}
print("latest_run:", latest.get("id"), latest.get("status"))
print(
    "entries_seen=", latest.get("entries_seen"),
    "inserted_new=", latest.get("inserted_new"),
    "relevant_flagged=", latest.get("relevant_flagged"),
    "anomalies=", latest.get("anomalies_count"),
)

sev = {item["severity"]: item["count"] for item in payload.get("severity_counts", [])}
print("severity_counts:", sev)

kpis = payload.get("kpis") or {}
print(
    "kpis:",
    {
        "success_rate_pct": kpis.get("success_rate_pct"),
        "avg_duration_sec": kpis.get("avg_duration_sec"),
        "avg_anomalies_per_run": kpis.get("avg_anomalies_per_run"),
        "avg_entries_seen": kpis.get("avg_entries_seen"),
    },
)

for item in payload.get("recent_anomalies", [])[:5]:
    print(f"- [{item['severity']}] {item['source_name']}: {item['message']}")

strict = os.environ.get("STRICT", "0") == "1"
if not strict:
    sys.exit(0)

if latest.get("status") != "success":
    print("STRICT FAIL: latest run is not success")
    sys.exit(2)

min_success_rate = float(os.environ.get("MIN_SUCCESS_RATE", "70"))
if float(kpis.get("success_rate_pct") or 0.0) < min_success_rate:
    print(
        "STRICT FAIL: success_rate_pct below threshold",
        kpis.get("success_rate_pct"),
        "<",
        min_success_rate,
    )
    sys.exit(2)

max_avg_anomalies = float(os.environ.get("MAX_AVG_ANOMALIES", "25"))
if float(kpis.get("avg_anomalies_per_run") or 0.0) > max_avg_anomalies:
    print(
        "STRICT FAIL: avg_anomalies_per_run above threshold",
        kpis.get("avg_anomalies_per_run"),
        ">",
        max_avg_anomalies,
    )
    sys.exit(2)
PY
