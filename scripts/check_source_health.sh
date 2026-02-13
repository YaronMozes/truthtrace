#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${1:-http://127.0.0.1:8000}"
STRICT="${STRICT:-0}"
MAX_UNHEALTHY_PCT="${MAX_UNHEALTHY_PCT:-45}"
MAX_DOWN_SOURCES="${MAX_DOWN_SOURCES:-4}"

payload="$(curl -fsS -4 "${BASE_URL}/ops/source-health?days=14&runs_per_source=12&limit=400" || true)"
if [[ -z "${payload}" ]]; then
  echo "could not reach ${BASE_URL}"
  exit 1
fi

PAYLOAD="${payload}" STRICT="${STRICT}" MAX_UNHEALTHY_PCT="${MAX_UNHEALTHY_PCT}" MAX_DOWN_SOURCES="${MAX_DOWN_SOURCES}" python3 - <<'PY'
import json
import os
import sys

payload = json.loads(os.environ["PAYLOAD"])
if not payload.get("available"):
    print("source health unavailable:", payload.get("error"))
    sys.exit(1)

summary = payload.get("summary") or {}
total = int(summary.get("total_sources") or 0)
unhealthy = int(summary.get("unhealthy_sources") or 0)
status_counts = {
    str(item.get("status")): int(item.get("count") or 0)
    for item in (summary.get("status_counts") or [])
}

unhealthy_pct = (100.0 * unhealthy / total) if total > 0 else 0.0

print("source_health:")
print("  total_sources=", total)
print("  unhealthy_sources=", unhealthy, f"({unhealthy_pct:.1f}%)")
print("  status_counts=", status_counts)

items = payload.get("items") or []
problematic = [item for item in items if item.get("status") not in {"healthy"}]
for item in problematic[:10]:
    print(
        "-",
        item.get("status"),
        item.get("source_name"),
        f"lang={item.get('lang')}",
        f"feed_ok={item.get('feed_success_pct')}%",
        f"no_new_streak={item.get('no_new_streak')}",
        f"reason={item.get('status_reason')}",
    )

strict = os.environ.get("STRICT", "0") == "1"
if not strict:
    sys.exit(0)

max_unhealthy_pct = float(os.environ.get("MAX_UNHEALTHY_PCT", "45"))
if unhealthy_pct > max_unhealthy_pct:
    print(
        "STRICT FAIL: unhealthy source percentage too high",
        f"{unhealthy_pct:.1f}%",
        ">",
        f"{max_unhealthy_pct:.1f}%",
    )
    sys.exit(2)

max_down = int(float(os.environ.get("MAX_DOWN_SOURCES", "4")))
down_count = int(status_counts.get("down", 0))
if down_count > max_down:
    print(
        "STRICT FAIL: too many down sources",
        down_count,
        ">",
        max_down,
    )
    sys.exit(2)
PY
