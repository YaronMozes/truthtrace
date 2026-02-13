import pytest

api_main = pytest.importorskip("api.main")
source_health_decision = api_main._source_health_decision
streak_from_latest = api_main._streak_from_latest


def test_streak_from_latest_stops_on_first_non_matching():
    rows = [
        {"inserted_count": 0},
        {"inserted_count": 0},
        {"inserted_count": 2},
        {"inserted_count": 0},
    ]
    streak = streak_from_latest(rows, lambda item: int(item["inserted_count"]) <= 0)
    assert streak == 2


def test_source_health_marks_down_for_consecutive_feed_failures():
    rows = [
        {"feed_ok": False, "inserted_count": 0, "entries_seen": 0},
        {"feed_ok": False, "inserted_count": 0, "entries_seen": 0},
        {"feed_ok": True, "inserted_count": 1, "entries_seen": 10},
    ]
    status, reason = source_health_decision(
        rows=rows,
        avg_seen=8.0,
        avg_ratio=0.12,
        feed_success_pct=40.0,
    )

    assert status == "down"
    assert "failed" in reason.lower()


def test_source_health_marks_stale_when_no_new_for_many_runs():
    rows = [
        {"feed_ok": True, "inserted_count": 0, "entries_seen": 9},
        {"feed_ok": True, "inserted_count": 0, "entries_seen": 8},
        {"feed_ok": True, "inserted_count": 0, "entries_seen": 10},
        {"feed_ok": True, "inserted_count": 0, "entries_seen": 7},
        {"feed_ok": True, "inserted_count": 0, "entries_seen": 6},
        {"feed_ok": True, "inserted_count": 0, "entries_seen": 8},
    ]
    status, reason = source_health_decision(
        rows=rows,
        avg_seen=8.0,
        avg_ratio=0.1,
        feed_success_pct=100.0,
    )

    assert status == "stale"
    assert "no new inserts" in reason.lower()


def test_source_health_marks_low_relevance_for_weak_source():
    rows = [
        {"feed_ok": True, "inserted_count": 1, "entries_seen": 12},
        {"feed_ok": True, "inserted_count": 1, "entries_seen": 11},
        {"feed_ok": True, "inserted_count": 1, "entries_seen": 13},
    ]
    status, reason = source_health_decision(
        rows=rows,
        avg_seen=12.0,
        avg_ratio=0.01,
        feed_success_pct=100.0,
    )

    assert status == "low_relevance"
    assert "relevance" in reason.lower()


def test_source_health_marks_healthy_when_metrics_are_stable():
    rows = [
        {"feed_ok": True, "inserted_count": 2, "entries_seen": 14},
        {"feed_ok": True, "inserted_count": 1, "entries_seen": 12},
        {"feed_ok": True, "inserted_count": 2, "entries_seen": 15},
    ]
    status, reason = source_health_decision(
        rows=rows,
        avg_seen=13.7,
        avg_ratio=0.16,
        feed_success_pct=100.0,
    )

    assert status == "healthy"
    assert "stable" in reason.lower()
