import argparse
import html
import json
import os
import re
from datetime import datetime, timezone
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

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sources (
  id SERIAL PRIMARY KEY,
  name TEXT UNIQUE NOT NULL,
  lang TEXT NOT NULL CHECK (lang IN ('en', 'he', 'ar')),
  rss_url TEXT NOT NULL,
  enabled BOOLEAN NOT NULL DEFAULT TRUE,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS articles_raw (
  id BIGSERIAL PRIMARY KEY,
  source_id INT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
  url TEXT NOT NULL,
  title TEXT,
  published_at TIMESTAMPTZ,
  fetched_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  summary TEXT,
  raw_entry JSONB NOT NULL,
  UNIQUE (source_id, url)
);

CREATE INDEX IF NOT EXISTS idx_articles_raw_source ON articles_raw(source_id);
CREATE INDEX IF NOT EXISTS idx_articles_raw_published_at ON articles_raw(published_at);
CREATE INDEX IF NOT EXISTS idx_articles_raw_fetched_at ON articles_raw(fetched_at);

CREATE TABLE IF NOT EXISTS israel_article_analysis (
  raw_id BIGINT PRIMARY KEY REFERENCES articles_raw(id) ON DELETE CASCADE,
  source_id INT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
  lang TEXT NOT NULL CHECK (lang IN ('en', 'he', 'ar')),
  is_relevant BOOLEAN NOT NULL,
  relevance_score DOUBLE PRECISION NOT NULL DEFAULT 0,
  matched_terms TEXT[] NOT NULL DEFAULT '{}',
  frame TEXT NOT NULL CHECK (
    frame IN (
      'security',
      'diplomacy',
      'domestic',
      'humanitarian',
      'legal',
      'economy',
      'mixed'
    )
  ),
  frame_scores JSONB NOT NULL DEFAULT '{}'::jsonb,
  tone_rule TEXT NOT NULL CHECK (tone_rule IN ('supportive', 'neutral', 'critical')),
  tone_rule_score DOUBLE PRECISION NOT NULL DEFAULT 0,
  tone_model TEXT,
  tone_model_score DOUBLE PRECISION,
  tone_model_margin DOUBLE PRECISION,
  tone_final_source TEXT NOT NULL DEFAULT 'rule' CHECK (tone_final_source IN ('rule', 'model')),
  tone TEXT NOT NULL CHECK (tone IN ('supportive', 'neutral', 'critical')),
  tone_score DOUBLE PRECISION NOT NULL DEFAULT 0,
  top_terms TEXT[] NOT NULL DEFAULT '{}',
  snippet TEXT,
  analyzed_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_israel_analysis_relevance
ON israel_article_analysis(is_relevant, relevance_score DESC);
CREATE INDEX IF NOT EXISTS idx_israel_analysis_source_lang
ON israel_article_analysis(source_id, lang);
CREATE INDEX IF NOT EXISTS idx_israel_analysis_frame ON israel_article_analysis(frame);
CREATE INDEX IF NOT EXISTS idx_israel_analysis_tone ON israel_article_analysis(tone);
CREATE INDEX IF NOT EXISTS idx_israel_analysis_tone_final_source
ON israel_article_analysis(tone_final_source);
CREATE INDEX IF NOT EXISTS idx_israel_analysis_analyzed_at
ON israel_article_analysis(analyzed_at DESC);

CREATE TABLE IF NOT EXISTS pipeline_runs (
  id BIGSERIAL PRIMARY KEY,
  started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  ended_at TIMESTAMPTZ,
  status TEXT NOT NULL CHECK (status IN ('running', 'success', 'failed')),
  max_entries_per_source INT NOT NULL,
  sources_configured INT NOT NULL,
  entries_seen INT NOT NULL DEFAULT 0,
  inserted_new INT NOT NULL DEFAULT 0,
  relevant_flagged INT NOT NULL DEFAULT 0,
  anomalies_count INT NOT NULL DEFAULT 0,
  error_summary TEXT
);

CREATE INDEX IF NOT EXISTS idx_pipeline_runs_started_at ON pipeline_runs(started_at DESC);
CREATE INDEX IF NOT EXISTS idx_pipeline_runs_status ON pipeline_runs(status);

CREATE TABLE IF NOT EXISTS source_ingest_metrics (
  id BIGSERIAL PRIMARY KEY,
  run_id BIGINT NOT NULL REFERENCES pipeline_runs(id) ON DELETE CASCADE,
  source_id INT NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
  source_name TEXT NOT NULL,
  lang TEXT NOT NULL CHECK (lang IN ('en', 'he', 'ar')),
  entries_seen INT NOT NULL DEFAULT 0,
  inserted_count INT NOT NULL DEFAULT 0,
  relevant_count INT NOT NULL DEFAULT 0,
  relevant_ratio DOUBLE PRECISION NOT NULL DEFAULT 0,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_source_ingest_metrics_run_id
ON source_ingest_metrics(run_id);
CREATE INDEX IF NOT EXISTS idx_source_ingest_metrics_source_id
ON source_ingest_metrics(source_id);
CREATE INDEX IF NOT EXISTS idx_source_ingest_metrics_created_at
ON source_ingest_metrics(created_at DESC);

CREATE TABLE IF NOT EXISTS pipeline_anomalies (
  id BIGSERIAL PRIMARY KEY,
  run_id BIGINT NOT NULL REFERENCES pipeline_runs(id) ON DELETE CASCADE,
  source_id INT REFERENCES sources(id) ON DELETE SET NULL,
  source_name TEXT,
  anomaly_type TEXT NOT NULL,
  severity TEXT NOT NULL CHECK (severity IN ('info', 'warn', 'high')),
  message TEXT NOT NULL,
  details JSONB NOT NULL DEFAULT '{}'::jsonb,
  detected_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_pipeline_anomalies_run_id
ON pipeline_anomalies(run_id);
CREATE INDEX IF NOT EXISTS idx_pipeline_anomalies_detected_at
ON pipeline_anomalies(detected_at DESC);
CREATE INDEX IF NOT EXISTS idx_pipeline_anomalies_severity
ON pipeline_anomalies(severity);
"""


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


def ensure_schema(conn) -> None:
    with conn.cursor() as cur:
        cur.execute(SCHEMA_SQL)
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
              entries_seen,
              inserted_count,
              relevant_count,
              relevant_ratio
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s);
            """,
            (
                run_id,
                int(stat["source_id"]),
                str(stat["name"]),
                str(stat["lang"]),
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
        ratio = float(relevant) / float(seen) if seen > 0 else 0.0

        avg_seen, avg_ratio, avg_inserted = source_baseline(cur, source_id, run_id)
        if avg_seen <= 0:
            continue

        sample_limited = (
            max_entries_per_source > 0
            and seen >= max_entries_per_source
            and avg_seen > float(max_entries_per_source)
        )

        details = {
            "current_seen": seen,
            "current_inserted": inserted,
            "current_relevant": relevant,
            "current_ratio": round(ratio, 4),
            "avg_seen": round(avg_seen, 2),
            "avg_ratio": round(avg_ratio, 4),
            "avg_inserted": round(avg_inserted, 2),
            "sample_limited": sample_limited,
        }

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
                feed = feedparser.parse(source["rss"])
                entries = list(feed.entries)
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
        print(
            f" - {stat['name']} ({stat['lang']}): "
            f"seen={stat['seen']}, inserted={stat['inserted']}, "
            f"relevant={stat['relevant']}"
        )

    if anomalies:
        for item in anomalies[:10]:
            print(
                f" ! [{item['severity']}] {item['source_name']}: "
                f"{item['anomaly_type']} - {item['message']}"
            )


if __name__ == "__main__":
    main()
