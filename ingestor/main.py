import argparse
import html
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from typing import Any

import feedparser
import psycopg2
import yaml
from psycopg2.extras import Json

try:
    from ingestor.israel_analysis_utils import (
        choose_final_tone,
        classify_frame,
        classify_tone,
        detect_israel_relevance,
        to_snippet,
        top_terms,
    )
except ModuleNotFoundError:
    from israel_analysis_utils import (  # type: ignore
        choose_final_tone,
        classify_frame,
        classify_tone,
        detect_israel_relevance,
        to_snippet,
        top_terms,
    )

try:
    from ingestor.ml.tone_inference import predict_tone_model
except ModuleNotFoundError:
    from ml.tone_inference import predict_tone_model  # type: ignore

TAG_RE = re.compile(r"<[^>]+>")


def env_float(name: str, default: float) -> float:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


TONE_MODEL_MIN_CONFIDENCE = env_float("TONE_MODEL_MIN_CONFIDENCE", 0.76)
TONE_MODEL_MIN_MARGIN = env_float("TONE_MODEL_MIN_MARGIN", 0.18)


def env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing env var: {name}")
    return value


def parse_dt(struct_time_obj):
    if not struct_time_obj:
        return None
    try:
        return datetime(*struct_time_obj[:6], tzinfo=timezone.utc)
    except Exception:
        return None


def clean_text(value: str | None) -> str:
    raw = html.unescape(value or "")
    no_tags = TAG_RE.sub(" ", raw)
    compact = " ".join(no_tags.split())
    return compact.strip()


def safe_int(value: Any, default: int = 0) -> int:
    try:
        if value is None:
            return default
        return int(value)
    except Exception:
        return default


def normalize_error_text(value: Any, max_len: int = 280) -> str | None:
    text = str(value or "").strip()
    if not text:
        return None
    compact = " ".join(text.split())
    if len(compact) <= max_len:
        return compact
    return compact[: max_len - 3].rstrip() + "..."


def load_schema_sql() -> str:
    configured_path = (os.getenv("DB_SCHEMA_SQL_PATH") or "").strip()
    candidate_paths: list[Path] = []
    if configured_path:
        candidate_paths.append(Path(configured_path))

    # Local repo path and in-container path.
    candidate_paths.append(Path(__file__).resolve().parents[1] / "db" / "init.sql")
    candidate_paths.append(Path("/app/db/init.sql"))

    seen: set[str] = set()
    for path in candidate_paths:
        path_key = str(path)
        if path_key in seen:
            continue
        seen.add(path_key)
        if not path.exists():
            continue
        return path.read_text(encoding="utf-8")

    options = ", ".join(sorted(seen))
    raise RuntimeError(
        "Could not locate database schema SQL. "
        f"Tried: {options}. Set DB_SCHEMA_SQL_PATH if needed."
    )


def ensure_schema(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(load_schema_sql())
        cur.execute(
            """
            ALTER TABLE israel_article_analysis
              ADD COLUMN IF NOT EXISTS tone_rule TEXT,
              ADD COLUMN IF NOT EXISTS tone_rule_score DOUBLE PRECISION,
              ADD COLUMN IF NOT EXISTS tone_model TEXT,
              ADD COLUMN IF NOT EXISTS tone_model_score DOUBLE PRECISION,
              ADD COLUMN IF NOT EXISTS tone_model_margin DOUBLE PRECISION,
              ADD COLUMN IF NOT EXISTS tone_final_source TEXT;
            """
        )
        cur.execute(
            """
            UPDATE israel_article_analysis
            SET
              tone_rule = COALESCE(tone_rule, tone),
              tone_rule_score = COALESCE(tone_rule_score, tone_score),
              tone_final_source = COALESCE(NULLIF(tone_final_source, ''), 'rule')
            WHERE tone_rule IS NULL
               OR tone_rule_score IS NULL
               OR tone_final_source IS NULL
               OR tone_final_source = '';
            """
        )
        cur.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_israel_analysis_tone_final_source
            ON israel_article_analysis(tone_final_source);
            """
        )
        cur.execute(
            """
            ALTER TABLE source_ingest_metrics
              ADD COLUMN IF NOT EXISTS feed_ok BOOLEAN NOT NULL DEFAULT TRUE,
              ADD COLUMN IF NOT EXISTS feed_status INT,
              ADD COLUMN IF NOT EXISTS feed_bozo BOOLEAN NOT NULL DEFAULT FALSE,
              ADD COLUMN IF NOT EXISTS feed_error TEXT,
              ADD COLUMN IF NOT EXISTS fetch_duration_ms INT NOT NULL DEFAULT 0,
              ADD COLUMN IF NOT EXISTS fetched_entries INT NOT NULL DEFAULT 0;
            """
        )


def upsert_article(
    cur,
    source_id: int,
    url: str,
    title: str,
    published_at,
    summary: str,
    raw_entry: str,
):
    cur.execute(
        """
        INSERT INTO articles_raw(source_id, url, title, published_at, summary, raw_entry)
        VALUES (%s, %s, %s, %s, %s, %s::jsonb)
        ON CONFLICT (source_id, url)
        DO UPDATE SET
          title = COALESCE(EXCLUDED.title, articles_raw.title),
          published_at = COALESCE(EXCLUDED.published_at, articles_raw.published_at),
          summary = COALESCE(NULLIF(EXCLUDED.summary, ''), articles_raw.summary),
          raw_entry = EXCLUDED.raw_entry,
          fetched_at = NOW()
        RETURNING id, (xmax = 0) AS inserted;
        """,
        (source_id, url, title or None, published_at, summary or None, raw_entry),
    )
    raw_id, inserted = cur.fetchone()
    return int(raw_id), bool(inserted)


def upsert_analysis(cur, raw_id: int, source_id: int, lang: str, title: str, summary: str) -> bool:
    text = f"{title}\n{summary}".strip()

    is_relevant, relevance_score, matched_terms = detect_israel_relevance(title, summary, lang)
    frame, frame_scores = classify_frame(title, summary, lang)
    tone_rule, tone_rule_score = classify_tone(title, summary, lang)
    tone_model_pred = predict_tone_model(title=title, summary=summary, lang=lang)
    tone_model_label = tone_model_pred.get("label") if tone_model_pred else None
    tone_model_confidence = (
        float(tone_model_pred.get("confidence"))
        if tone_model_pred and tone_model_pred.get("confidence") is not None
        else None
    )
    tone_model_margin = (
        float(tone_model_pred.get("margin"))
        if tone_model_pred and tone_model_pred.get("margin") is not None
        else None
    )
    tone, tone_score, tone_final_source = choose_final_tone(
        rule_tone=tone_rule,
        rule_score=float(tone_rule_score),
        model_label=tone_model_label,
        model_confidence=tone_model_confidence,
        model_margin=tone_model_margin,
        min_confidence=float(TONE_MODEL_MIN_CONFIDENCE),
        min_margin=float(TONE_MODEL_MIN_MARGIN),
    )
    terms = top_terms(text, limit=8)
    snippet = to_snippet(summary or title, max_chars=240)

    cur.execute(
        """
        INSERT INTO israel_article_analysis(
          raw_id, source_id, lang, is_relevant, relevance_score,
          matched_terms, frame, frame_scores,
          tone_rule, tone_rule_score, tone_model, tone_model_score,
          tone_model_margin, tone_final_source, tone, tone_score,
          top_terms, snippet, analyzed_at
        )
        VALUES (
          %s, %s, %s, %s, %s, %s, %s, %s,
          %s, %s, %s, %s, %s, %s, %s, %s,
          %s, %s, NOW()
        )
        ON CONFLICT (raw_id)
        DO UPDATE SET
          source_id = EXCLUDED.source_id,
          lang = EXCLUDED.lang,
          is_relevant = EXCLUDED.is_relevant,
          relevance_score = EXCLUDED.relevance_score,
          matched_terms = EXCLUDED.matched_terms,
          frame = EXCLUDED.frame,
          frame_scores = EXCLUDED.frame_scores,
          tone_rule = EXCLUDED.tone_rule,
          tone_rule_score = EXCLUDED.tone_rule_score,
          tone_model = EXCLUDED.tone_model,
          tone_model_score = EXCLUDED.tone_model_score,
          tone_model_margin = EXCLUDED.tone_model_margin,
          tone_final_source = EXCLUDED.tone_final_source,
          tone = EXCLUDED.tone,
          tone_score = EXCLUDED.tone_score,
          top_terms = EXCLUDED.top_terms,
          snippet = EXCLUDED.snippet,
          analyzed_at = NOW();
        """,
        (
            raw_id,
            source_id,
            lang,
            is_relevant,
            relevance_score,
            matched_terms,
            frame,
            Json(frame_scores),
            tone_rule,
            float(tone_rule_score),
            tone_model_label,
            tone_model_confidence,
            tone_model_margin,
            tone_final_source,
            tone,
            float(tone_score),
            terms,
            snippet,
        ),
    )

    return is_relevant


def start_pipeline_run(
    cur,
    *,
    max_entries_per_source: int,
    sources_configured: int,
) -> int:
    cur.execute(
        """
        INSERT INTO pipeline_runs(
          status,
          max_entries_per_source,
          sources_configured
        )
        VALUES ('running', %s, %s)
        RETURNING id;
        """,
        (max_entries_per_source, sources_configured),
    )
    return int(cur.fetchone()[0])


def finish_pipeline_run(
    cur,
    *,
    run_id: int,
    status: str,
    entries_seen: int,
    inserted_new: int,
    relevant_flagged: int,
    anomalies_count: int,
    error_summary: str | None,
) -> None:
    cur.execute(
        """
        UPDATE pipeline_runs
        SET
          ended_at = NOW(),
          status = %s,
          entries_seen = %s,
          inserted_new = %s,
          relevant_flagged = %s,
          anomalies_count = %s,
          error_summary = %s
        WHERE id = %s;
        """,
        (
            status,
            entries_seen,
            inserted_new,
            relevant_flagged,
            anomalies_count,
            error_summary,
            run_id,
        ),
    )


def record_source_metrics(cur, run_id: int, source_stats: list[dict[str, Any]]) -> None:
    for stat in source_stats:
        seen = int(stat["seen"])
        relevant = int(stat["relevant"])
        ratio = float(relevant) / float(seen) if seen > 0 else 0.0
        cur.execute(
            """
            INSERT INTO source_ingest_metrics(
              run_id,
              source_id,
              source_name,
              lang,
              feed_ok,
              feed_status,
              feed_bozo,
              feed_error,
              fetch_duration_ms,
              fetched_entries,
              entries_seen,
              inserted_count,
              relevant_count,
              relevant_ratio
            )
            VALUES (
              %s, %s, %s, %s,
              %s, %s, %s, %s, %s, %s,
              %s, %s, %s, %s
            );
            """,
            (
                run_id,
                int(stat["source_id"]),
                str(stat["name"]),
                str(stat["lang"]),
                bool(stat.get("feed_ok", True)),
                safe_int(stat.get("feed_status"), default=0) or None,
                bool(stat.get("feed_bozo", False)),
                normalize_error_text(stat.get("feed_error")),
                max(0, safe_int(stat.get("fetch_duration_ms"), default=0)),
                max(0, safe_int(stat.get("fetched_entries"), default=0)),
                seen,
                int(stat["inserted"]),
                relevant,
                ratio,
            ),
        )


def source_baseline(cur, source_id: int, run_id: int) -> tuple[float, float, float]:
    cur.execute(
        """
        SELECT
          COALESCE(AVG(entries_seen), 0.0) AS avg_seen,
          COALESCE(AVG(relevant_ratio), 0.0) AS avg_ratio,
          COALESCE(AVG(inserted_count), 0.0) AS avg_inserted
        FROM (
          SELECT entries_seen, relevant_ratio, inserted_count
          FROM source_ingest_metrics
          WHERE source_id = %s
            AND run_id <> %s
          ORDER BY id DESC
          LIMIT 20
        ) recent;
        """,
        (source_id, run_id),
    )
    row = cur.fetchone()
    avg_seen, avg_ratio, avg_inserted = row or (0.0, 0.0, 0.0)
    return float(avg_seen or 0.0), float(avg_ratio or 0.0), float(avg_inserted or 0.0)


def consecutive_no_new_streak(cur, source_id: int, lookback: int = 12) -> int:
    cur.execute(
        """
        SELECT inserted_count
        FROM source_ingest_metrics
        WHERE source_id = %s
        ORDER BY id DESC
        LIMIT %s;
        """,
        (source_id, max(1, int(lookback))),
    )
    rows = cur.fetchall()
    streak = 0
    for (inserted_count,) in rows:
        if int(inserted_count or 0) > 0:
            break
        streak += 1
    return streak


def consecutive_feed_fail_streak(cur, source_id: int, lookback: int = 8) -> int:
    cur.execute(
        """
        SELECT feed_ok
        FROM source_ingest_metrics
        WHERE source_id = %s
        ORDER BY id DESC
        LIMIT %s;
        """,
        (source_id, max(1, int(lookback))),
    )
    rows = cur.fetchall()
    streak = 0
    for (feed_ok,) in rows:
        if bool(feed_ok):
            break
        streak += 1
    return streak


def detect_anomalies(
    cur,
    *,
    run_id: int,
    source_stats: list[dict[str, Any]],
    max_entries_per_source: int,
) -> list[dict[str, Any]]:
    anomalies: list[dict[str, Any]] = []

    for stat in source_stats:
        source_id = int(stat["source_id"])
        name = str(stat["name"])
        seen = int(stat["seen"])
        inserted = int(stat["inserted"])
        relevant = int(stat["relevant"])
        fetched_entries = max(0, safe_int(stat.get("fetched_entries"), default=0))
        feed_ok = bool(stat.get("feed_ok", True))
        feed_status = safe_int(stat.get("feed_status"), default=0) or None
        feed_bozo = bool(stat.get("feed_bozo", False))
        feed_error = normalize_error_text(stat.get("feed_error"))
        fetch_duration_ms = max(0, safe_int(stat.get("fetch_duration_ms"), default=0))
        ratio = float(relevant) / float(seen) if seen > 0 else 0.0

        avg_seen, avg_ratio, avg_inserted = source_baseline(cur, source_id, run_id)
        if avg_seen <= 0:
            if not feed_ok:
                anomalies.append(
                    {
                        "source_id": source_id,
                        "source_name": name,
                        "anomaly_type": "source_fetch_failure",
                        "severity": "high",
                        "message": "Source feed fetch failed on initial runs.",
                        "details": {
                            "feed_status": feed_status,
                            "feed_bozo": feed_bozo,
                            "feed_error": feed_error,
                            "fetch_duration_ms": fetch_duration_ms,
                        },
                    }
                )
            continue

        sample_limited = (
            max_entries_per_source > 0
            and seen >= max_entries_per_source
            and avg_seen > float(max_entries_per_source)
        )
        no_new_streak = consecutive_no_new_streak(cur, source_id)
        fetch_fail_streak = consecutive_feed_fail_streak(cur, source_id)

        details = {
            "feed_ok": feed_ok,
            "feed_status": feed_status,
            "feed_bozo": feed_bozo,
            "feed_error": feed_error,
            "fetch_duration_ms": fetch_duration_ms,
            "fetched_entries": fetched_entries,
            "current_seen": seen,
            "current_inserted": inserted,
            "current_relevant": relevant,
            "current_ratio": round(ratio, 4),
            "avg_seen": round(avg_seen, 2),
            "avg_ratio": round(avg_ratio, 4),
            "avg_inserted": round(avg_inserted, 2),
            "no_new_streak": no_new_streak,
            "fetch_fail_streak": fetch_fail_streak,
            "sample_limited": sample_limited,
        }

        if not feed_ok:
            anomalies.append(
                {
                    "source_id": source_id,
                    "source_name": name,
                    "anomaly_type": "source_fetch_failure",
                    "severity": "high" if fetch_fail_streak >= 2 else "warn",
                    "message": (
                        "Feed fetch failed."
                        if fetch_fail_streak < 2
                        else f"Feed fetch failed for {fetch_fail_streak} consecutive runs."
                    ),
                    "details": details,
                }
            )
            continue

        if feed_bozo and feed_error:
            anomalies.append(
                {
                    "source_id": source_id,
                    "source_name": name,
                    "anomaly_type": "source_parse_warning",
                    "severity": "warn",
                    "message": "Feed parsed with bozo warning/exception metadata.",
                    "details": details,
                }
            )

        if not sample_limited and avg_seen >= 8 and fetched_entries == 0:
            anomalies.append(
                {
                    "source_id": source_id,
                    "source_name": name,
                    "anomaly_type": "source_empty_feed",
                    "severity": "warn",
                    "message": "Feed returned no entries.",
                    "details": details,
                }
            )

        if (
            not sample_limited
            and avg_inserted >= 1.2
            and no_new_streak >= 3
            and seen >= 6
        ):
            anomalies.append(
                {
                    "source_id": source_id,
                    "source_name": name,
                    "anomaly_type": "source_stale_no_new",
                    "severity": "high" if no_new_streak >= 6 else "warn",
                    "message": (
                        f"No new inserts for {no_new_streak} consecutive runs."
                    ),
                    "details": details,
                }
            )

        if not sample_limited and avg_seen >= 10 and seen < max(2.0, avg_seen * 0.35):
            anomalies.append(
                {
                    "source_id": source_id,
                    "source_name": name,
                    "anomaly_type": "source_volume_drop",
                    "severity": "warn",
                    "message": f"Source volume dropped: {seen} vs baseline {avg_seen:.1f}.",
                    "details": details,
                }
            )

        if not sample_limited and avg_seen >= 10 and seen > (avg_seen * 2.6):
            anomalies.append(
                {
                    "source_id": source_id,
                    "source_name": name,
                    "anomaly_type": "source_volume_spike",
                    "severity": "info",
                    "message": f"Source volume spiked: {seen} vs baseline {avg_seen:.1f}.",
                    "details": details,
                }
            )

        if (
            not sample_limited
            and avg_seen >= 12
            and avg_inserted >= 1.5
            and inserted == 0
            and seen >= 8
        ):
            anomalies.append(
                {
                    "source_id": source_id,
                    "source_name": name,
                    "anomaly_type": "source_no_new_items",
                    "severity": "warn",
                    "message": "Source returned items but inserted no new rows.",
                    "details": details,
                }
            )

        if seen >= 8 and avg_ratio >= 0.08 and ratio < (avg_ratio * 0.3):
            anomalies.append(
                {
                    "source_id": source_id,
                    "source_name": name,
                    "anomaly_type": "relevance_ratio_drop",
                    "severity": "warn",
                    "message": (
                        "Israel relevance ratio dropped sharply "
                        f"({ratio:.2f} vs baseline {avg_ratio:.2f})."
                    ),
                    "details": details,
                }
            )

        high_ratio_threshold = max(0.35, (avg_ratio * 2.4) + 0.05)
        if seen >= 8 and ratio > high_ratio_threshold:
            anomalies.append(
                {
                    "source_id": source_id,
                    "source_name": name,
                    "anomaly_type": "relevance_ratio_spike",
                    "severity": "info",
                    "message": (
                        "Israel relevance ratio spiked "
                        f"({ratio:.2f} vs baseline {avg_ratio:.2f})."
                    ),
                    "details": details,
                }
            )

    return anomalies


def persist_anomalies(cur, run_id: int, anomalies: list[dict[str, Any]]) -> None:
    for item in anomalies:
        cur.execute(
            """
            INSERT INTO pipeline_anomalies(
              run_id,
              source_id,
              source_name,
              anomaly_type,
              severity,
              message,
              details
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb);
            """,
            (
                run_id,
                int(item["source_id"]),
                str(item["source_name"]),
                str(item["anomaly_type"]),
                str(item["severity"]),
                str(item["message"]),
                json.dumps(item["details"], ensure_ascii=False),
            ),
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--max-entries-per-source",
        type=int,
        default=50,
        help="RSS entries to process per source each run (<=0 means unlimited).",
    )
    args = ap.parse_args()

    sources_path = env("SOURCES_YAML")
    with open(sources_path, "r", encoding="utf-8") as file_handle:
        cfg = yaml.safe_load(file_handle)

    conn = psycopg2.connect(
        host=env("PGHOST"),
        port=int(os.getenv("PGPORT", "5432")),
        dbname=env("PGDATABASE"),
        user=env("PGUSER"),
        password=env("PGPASSWORD"),
    )
    conn.autocommit = True

    ensure_schema(conn)

    run_id: int | None = None
    total_seen = 0
    total_inserted = 0
    total_relevant = 0
    anomalies: list[dict[str, Any]] = []
    source_stats: list[dict[str, Any]] = []

    try:
        with conn.cursor() as cur:
            for source in cfg["sources"]:
                cur.execute(
                    """
                    INSERT INTO sources(name, lang, rss_url, enabled)
                    VALUES (%s, %s, %s, TRUE)
                    ON CONFLICT (name)
                    DO UPDATE SET
                      lang = EXCLUDED.lang,
                      rss_url = EXCLUDED.rss_url,
                      enabled = TRUE
                    RETURNING id;
                    """,
                    (source["name"], source["lang"], source["rss"]),
                )
                source["id"] = int(cur.fetchone()[0])

            run_id = start_pipeline_run(
                cur,
                max_entries_per_source=int(args.max_entries_per_source),
                sources_configured=len(cfg["sources"]),
            )

            source_names = [source["name"] for source in cfg["sources"]]
            cur.execute(
                """
                UPDATE sources
                SET enabled = FALSE
                WHERE NOT (name = ANY(%s));
                """,
                (source_names,),
            )

            cur.execute(
                """
                DELETE FROM sources s
                WHERE s.enabled = FALSE
                  AND NOT EXISTS (
                    SELECT 1
                    FROM articles_raw a
                    WHERE a.source_id = s.id
                  );
                """
            )

            for source in cfg["sources"]:
                fetch_started = perf_counter()
                feed_ok = True
                feed_status: int | None = None
                feed_bozo = False
                feed_error: str | None = None
                entries: list[Any] = []

                try:
                    feed = feedparser.parse(source["rss"])
                    entries = list(getattr(feed, "entries", []) or [])
                    feed_bozo = bool(getattr(feed, "bozo", False))
                    feed_status = safe_int(getattr(feed, "status", None), default=0) or None
                    if feed_status and feed_status >= 400:
                        feed_ok = False
                        feed_error = f"http_status_{feed_status}"
                    if feed_bozo:
                        feed_error = normalize_error_text(getattr(feed, "bozo_exception", None))
                        if not entries:
                            feed_ok = False
                except Exception as exc:
                    feed_ok = False
                    feed_error = normalize_error_text(exc)
                    entries = []

                fetch_duration_ms = int((perf_counter() - fetch_started) * 1000.0)
                fetched_entries = len(entries)

                if args.max_entries_per_source > 0:
                    entries = entries[: args.max_entries_per_source]

                source_seen = 0
                source_inserted = 0
                source_relevant = 0

                for entry in entries:
                    url = entry.get("link") or entry.get("id")
                    if not url:
                        continue

                    source_seen += 1
                    total_seen += 1

                    published = parse_dt(
                        entry.get("published_parsed") or entry.get("updated_parsed")
                    )
                    title = clean_text(entry.get("title"))
                    summary = clean_text(entry.get("summary") or entry.get("description"))
                    raw_entry = json.dumps(
                        {key: entry.get(key) for key in entry.keys()},
                        ensure_ascii=False,
                    )

                    raw_id, inserted = upsert_article(
                        cur,
                        source_id=source["id"],
                        url=url,
                        title=title,
                        published_at=published,
                        summary=summary,
                        raw_entry=raw_entry,
                    )
                    if inserted:
                        source_inserted += 1
                        total_inserted += 1

                    if upsert_analysis(cur, raw_id, source["id"], source["lang"], title, summary):
                        source_relevant += 1
                        total_relevant += 1

                source_stats.append(
                    {
                        "source_id": int(source["id"]),
                        "name": str(source["name"]),
                        "lang": str(source["lang"]),
                        "feed_ok": feed_ok,
                        "feed_status": feed_status,
                        "feed_bozo": feed_bozo,
                        "feed_error": feed_error,
                        "fetch_duration_ms": fetch_duration_ms,
                        "fetched_entries": fetched_entries,
                        "seen": source_seen,
                        "inserted": source_inserted,
                        "relevant": source_relevant,
                    }
                )

            if run_id is None:
                raise RuntimeError("Failed to create pipeline run record.")

            record_source_metrics(cur, run_id, source_stats)
            anomalies = detect_anomalies(
                cur,
                run_id=run_id,
                source_stats=source_stats,
                max_entries_per_source=int(args.max_entries_per_source),
            )
            persist_anomalies(cur, run_id, anomalies)

            finish_pipeline_run(
                cur,
                run_id=run_id,
                status="success",
                entries_seen=total_seen,
                inserted_new=total_inserted,
                relevant_flagged=total_relevant,
                anomalies_count=len(anomalies),
                error_summary=None,
            )

    except Exception as exc:
        if run_id is not None:
            with conn.cursor() as cur:
                finish_pipeline_run(
                    cur,
                    run_id=run_id,
                    status="failed",
                    entries_seen=total_seen,
                    inserted_new=total_inserted,
                    relevant_flagged=total_relevant,
                    anomalies_count=len(anomalies),
                    error_summary=str(exc)[:800],
                )
        raise
    finally:
        conn.close()

    print("TruthTrace Israel ingestion done.")
    print(
        f"entries_seen={total_seen}, inserted_new={total_inserted}, "
        f"relevant_flagged={total_relevant}, anomalies={len(anomalies)}"
    )
    for stat in source_stats:
        feed_status = f", status={stat['feed_status']}" if stat.get("feed_status") else ""
        feed_note = ""
        if not stat.get("feed_ok", True):
            feed_note = f", feed_error={stat.get('feed_error') or 'fetch_failed'}"
        elif stat.get("feed_bozo"):
            feed_note = ", feed_warning=bozo"
        print(
            f" - {stat['name']} ({stat['lang']}): "
            f"seen={stat['seen']}, inserted={stat['inserted']}, "
            f"relevant={stat['relevant']}, fetched={stat.get('fetched_entries', 0)}, "
            f"fetch_ms={stat.get('fetch_duration_ms', 0)}{feed_status}{feed_note}"
        )

    if anomalies:
        for item in anomalies[:10]:
            print(
                f" ! [{item['severity']}] {item['source_name']}: "
                f"{item['anomaly_type']} - {item['message']}"
            )


if __name__ == "__main__":
    main()
