from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from ingestor.ml.common import connect_db, ensure_dir, write_json, write_jsonl


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Export tone records + baseline metrics for local stance model work."
    )
    ap.add_argument("--days", type=int, default=45, help="Lookback window in days.")
    ap.add_argument("--limit", type=int, default=30000, help="Maximum rows to export.")
    ap.add_argument(
        "--out-dir",
        default="/tmp/truthtrace_ml",
        help="Output directory for benchmark JSON/JSONL files.",
    )
    ap.add_argument(
        "--sample-per-bucket",
        type=int,
        default=8,
        help="Low-confidence sample count per (lang,tone).",
    )
    return ap.parse_args()


def fetch_rows(days: int, limit: int) -> list[dict[str, Any]]:
    sql = """
        SELECT
            ia.raw_id,
            ia.lang,
            ia.tone,
            ia.tone_score,
            ia.frame,
            ia.relevance_score,
            s.name AS source,
            ar.url,
            ar.title,
            COALESCE(ar.summary, '') AS summary,
            COALESCE(ar.published_at, ar.fetched_at) AS ts
        FROM israel_article_analysis ia
        JOIN articles_raw ar ON ar.id = ia.raw_id
        JOIN sources s ON s.id = ar.source_id
        WHERE ia.is_relevant = TRUE
          AND COALESCE(ar.published_at, ar.fetched_at) >= NOW() - (%s * INTERVAL '1 day')
        ORDER BY COALESCE(ar.published_at, ar.fetched_at) DESC, ia.raw_id DESC
        LIMIT %s;
    """
    conn = connect_db()
    conn.autocommit = True
    try:
        with conn.cursor() as cur:
            cur.execute(sql, (days, limit))
            out: list[dict[str, Any]] = []
            for (
                raw_id,
                lang,
                tone,
                tone_score,
                frame,
                relevance_score,
                source,
                url,
                title,
                summary,
                ts,
            ) in cur.fetchall():
                out.append(
                    {
                        "raw_id": int(raw_id),
                        "lang": str(lang),
                        "tone": str(tone),
                        "tone_score": float(tone_score),
                        "frame": str(frame),
                        "relevance_score": float(relevance_score),
                        "source": str(source),
                        "url": str(url or ""),
                        "title": str(title or ""),
                        "summary": str(summary or ""),
                        "published_at": ts.isoformat() if isinstance(ts, datetime) else None,
                        "text": f"{title or ''}\n\n{summary or ''}".strip(),
                    }
                )
    finally:
        conn.close()
    return out


def build_report(
    rows: list[dict[str, Any]],
    sample_per_bucket: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    tone_counts = Counter()
    lang_counts = Counter()
    tone_by_lang: dict[str, Counter[str]] = defaultdict(Counter)
    by_source = Counter()
    low_conf_by_bucket: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for row in rows:
        tone = str(row["tone"])
        lang = str(row["lang"])
        source = str(row["source"])
        tone_counts[tone] += 1
        lang_counts[lang] += 1
        tone_by_lang[lang][tone] += 1
        by_source[source] += 1
        low_conf_by_bucket[(lang, tone)].append(row)

    audit_samples: list[dict[str, Any]] = []
    for bucket, bucket_rows in low_conf_by_bucket.items():
        lang, tone = bucket
        ranked = sorted(bucket_rows, key=lambda item: abs(float(item.get("tone_score", 0.0))))
        for item in ranked[:sample_per_bucket]:
            audit_samples.append(
                {
                    "raw_id": item["raw_id"],
                    "lang": lang,
                    "tone": tone,
                    "tone_score": item["tone_score"],
                    "source": item["source"],
                    "title": item["title"],
                    "summary": item["summary"][:320],
                    "url": item["url"],
                    "published_at": item["published_at"],
                }
            )

    report = {
        "rows": len(rows),
        "tone_counts": dict(sorted(tone_counts.items())),
        "lang_counts": dict(sorted(lang_counts.items())),
        "tone_by_lang": {
            lang: dict(sorted(counts.items())) for lang, counts in sorted(tone_by_lang.items())
        },
        "top_sources": [
            {"source": source, "articles": count} for source, count in by_source.most_common(25)
        ],
    }
    return report, audit_samples


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    rows = fetch_rows(days=int(args.days), limit=int(args.limit))
    report, audit_samples = build_report(rows, sample_per_bucket=int(args.sample_per_bucket))

    records_path = out_dir / "tone_records.jsonl"
    report_path = out_dir / "benchmark_report.json"
    sample_path = out_dir / "audit_low_conf_samples.jsonl"

    write_jsonl(records_path, rows)
    write_json(report_path, report)
    write_jsonl(sample_path, audit_samples)

    print(f"rows_exported={len(rows)}")
    print(f"report={report_path}")
    print(f"records={records_path}")
    print(f"audit_samples={sample_path}")
    print(f"tone_counts={report['tone_counts']}")
    print(f"lang_counts={report['lang_counts']}")


if __name__ == "__main__":
    main()
