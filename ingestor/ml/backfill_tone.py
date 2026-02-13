from __future__ import annotations

import argparse
from collections import Counter
from typing import Any

from ingestor.israel_analysis_utils import choose_final_tone, classify_tone
from ingestor.ml.common import connect_db
from ingestor.ml.tone_inference import model_status, predict_tone_model


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Backfill tone labels using rule + optional local model fusion."
    )
    ap.add_argument("--days", type=int, default=30, help="Lookback window in days.")
    ap.add_argument(
        "--limit",
        type=int,
        default=50000,
        help="Maximum relevant rows to backfill (most recent first).",
    )
    ap.add_argument(
        "--min-confidence",
        type=float,
        default=0.76,
        help="Model confidence threshold for overriding rule tone.",
    )
    ap.add_argument(
        "--min-margin",
        type=float,
        default=0.18,
        help="Model margin threshold for overriding rule tone.",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    model_meta = model_status()
    print(f"model_enabled={model_meta.get('enabled')} error={model_meta.get('error')}")

    conn = connect_db()
    conn.autocommit = False
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                  ia.raw_id,
                  ia.lang,
                  ia.tone,
                  ia.tone_score,
                  ar.title,
                  COALESCE(ar.summary, '')
                FROM israel_article_analysis ia
                JOIN articles_raw ar ON ar.id = ia.raw_id
                WHERE ia.is_relevant = TRUE
                  AND COALESCE(ar.published_at, ar.fetched_at) >= NOW() - (%s * INTERVAL '1 day')
                ORDER BY COALESCE(ar.published_at, ar.fetched_at) DESC, ia.raw_id DESC
                LIMIT %s;
                """,
                (int(args.days), int(args.limit)),
            )
            rows = cur.fetchall()

            transitions = Counter()
            updates: list[tuple[Any, ...]] = []
            for raw_id, lang, old_tone, old_tone_score, title, summary in rows:
                rule_tone, rule_score = classify_tone(title or "", summary or "", lang or "en")
                model_pred = predict_tone_model(
                    title=title or "",
                    summary=summary or "",
                    lang=lang or "en",
                )
                model_label = model_pred.get("label") if model_pred else None
                model_conf = float(model_pred.get("confidence")) if model_pred else None
                model_margin = float(model_pred.get("margin")) if model_pred else None
                final_tone, final_score, final_source = choose_final_tone(
                    rule_tone=rule_tone,
                    rule_score=float(rule_score),
                    model_label=model_label,
                    model_confidence=model_conf,
                    model_margin=model_margin,
                    min_confidence=float(args.min_confidence),
                    min_margin=float(args.min_margin),
                )
                transitions[(str(old_tone), final_tone)] += 1

                old_score_val = float(old_tone_score or 0.0)
                if final_tone != str(old_tone) or abs(final_score - old_score_val) > 1e-9:
                    updates.append(
                        (
                            rule_tone,
                            float(rule_score),
                            model_label,
                            model_conf,
                            model_margin,
                            final_source,
                            final_tone,
                            float(final_score),
                            int(raw_id),
                        )
                    )

            if updates:
                cur.executemany(
                    """
                    UPDATE israel_article_analysis
                    SET
                      tone_rule = %s,
                      tone_rule_score = %s,
                      tone_model = %s,
                      tone_model_score = %s,
                      tone_model_margin = %s,
                      tone_final_source = %s,
                      tone = %s,
                      tone_score = %s,
                      analyzed_at = NOW()
                    WHERE raw_id = %s;
                    """,
                    updates,
                )
            conn.commit()

        print(f"rows_scanned={len(rows)}")
        print(f"rows_updated={len(updates)}")
        print("transition_matrix:")
        for key in sorted(transitions):
            print(f"  {key[0]} -> {key[1]}: {transitions[key]}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
