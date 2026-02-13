from __future__ import annotations

import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from ingestor.ml.common import ensure_dir, read_jsonl, write_json, write_jsonl

TARGET_CLASSES = {"supportive", "neutral", "critical"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Build balanced silver dataset from local auto-labels + rule labels."
    )
    ap.add_argument("--records", default="/tmp/truthtrace_ml/tone_records.jsonl")
    ap.add_argument("--labels", default="/tmp/truthtrace_ml/tone_ml_labels.jsonl")
    ap.add_argument("--out-dir", default="/tmp/truthtrace_ml/silver")
    ap.add_argument("--min-conf", type=float, default=0.62)
    ap.add_argument("--min-margin", type=float, default=0.08)
    ap.add_argument(
        "--high-conf-override",
        type=float,
        default=0.82,
        help="Allow model-rule disagreement only above this confidence.",
    )
    ap.add_argument(
        "--max-per-bucket",
        type=int,
        default=1200,
        help="Maximum samples per (lang,label) bucket.",
    )
    ap.add_argument(
        "--rule-neutral-max-abs-score",
        type=float,
        default=0.07,
        help="Allow rule-neutral pseudo labels when |rule_score| is below this threshold.",
    )
    ap.add_argument(
        "--neutral-uncertain-conf-max",
        type=float,
        default=0.74,
        help="Treat model output as uncertain-neutral when top confidence is at most this value.",
    )
    ap.add_argument(
        "--neutral-uncertain-margin-max",
        type=float,
        default=0.18,
        help=(
            "Treat model output as uncertain-neutral when top-vs-second margin is "
            "at most this value."
        ),
    )
    ap.add_argument(
        "--neutral-to-polar-ratio",
        type=float,
        default=2.0,
        help="Per language, cap neutral rows to ratio * max(critical,supportive).",
    )
    ap.add_argument(
        "--neutral-min-per-lang",
        type=int,
        default=20,
        help="Per language minimum neutral rows kept after balancing.",
    )
    return ap.parse_args()


def norm_key(item: dict) -> str:
    title = " ".join(str(item.get("title") or "").lower().split())
    summary = " ".join(str(item.get("summary") or "").lower().split())
    source = str(item.get("source") or "").lower().strip()
    raw = f"{source}|{title}|{summary[:260]}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def split_for_index(index: int, total: int) -> str:
    if total <= 1:
        return "train"
    cutoff_train = int(total * 0.8)
    cutoff_val = int(total * 0.9)
    if index < cutoff_train:
        return "train"
    if index < cutoff_val:
        return "val"
    return "test"


def rank_row(item: dict) -> tuple[float, float, float, float, float]:
    conf = max(0.0, min(float(item.get("ml_confidence") or 0.0), 1.0))
    margin = max(0.0, min(float(item.get("ml_margin") or 0.0), 1.0))
    agreement = 1.0 if bool(item.get("agreement")) else 0.0
    rule_abs = min(abs(float(item.get("rule_score") or 0.0)), 1.0)
    source = str(item.get("label_source") or "ml")

    if source == "ml":
        return (3.0, conf, margin, agreement, 1.0 - rule_abs)
    if source == "rule_neutral":
        return (2.0, 1.0 - rule_abs, 1.0 - conf, 1.0 - margin, agreement)
    return (1.0, conf, margin, agreement, 1.0 - rule_abs)


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    records = {int(item["raw_id"]): item for item in read_jsonl(Path(args.records))}
    labels = read_jsonl(Path(args.labels))
    if not records:
        raise SystemExit("No records found. Run ingestor.ml.benchmark first.")
    if not labels:
        raise SystemExit("No labels found. Run ingestor.ml.auto_label_local first.")

    bucket_rows: dict[tuple[str, str], list[dict]] = defaultdict(list)
    stats = Counter()

    for row in labels:
        raw_id = int(row.get("raw_id"))
        record = records.get(raw_id)
        if not record:
            stats["missing_record"] += 1
            continue

        ml_label = str(row.get("ml_label") or "")
        if ml_label not in TARGET_CLASSES:
            stats["bad_label"] += 1
            continue

        conf = float(row.get("ml_confidence") or 0.0)
        margin = float(row.get("ml_margin") or 0.0)
        rule_tone = str(record.get("tone") or row.get("rule_tone") or "neutral")
        rule_score = float(record.get("tone_score") or 0.0)
        agreement = ml_label == rule_tone
        lang = str(record.get("lang") or "en")

        def push_row(
            label: str,
            label_source: str,
            *,
            row_raw_id: int,
            row_lang: str,
            row_rule_tone: str,
            row_rule_score: float,
            row_agreement: bool,
            row_conf: float,
            row_margin: float,
            row_record: dict,
        ) -> None:
            row_out = {
                "raw_id": row_raw_id,
                "lang": row_lang,
                "label": label,
                "label_source": label_source,
                "rule_label": row_rule_tone,
                "rule_score": row_rule_score,
                "agreement": row_agreement,
                "ml_confidence": row_conf,
                "ml_margin": row_margin,
                "source": row_record.get("source"),
                "title": row_record.get("title"),
                "summary": row_record.get("summary"),
                "url": row_record.get("url"),
                "published_at": row_record.get("published_at"),
                "text": row_record.get("text"),
                "dedupe_key": norm_key(row_record),
            }
            bucket_rows[(row_lang, label)].append(row_out)

        use_ml = conf >= float(args.min_conf) and margin >= float(args.min_margin)
        if use_ml and (agreement or conf >= float(args.high_conf_override)):
            push_row(
                ml_label,
                "ml",
                row_raw_id=raw_id,
                row_lang=lang,
                row_rule_tone=rule_tone,
                row_rule_score=rule_score,
                row_agreement=agreement,
                row_conf=conf,
                row_margin=margin,
                row_record=record,
            )
            stats["kept_ml"] += 1
        else:
            if conf < float(args.min_conf) or margin < float(args.min_margin):
                stats["low_confidence_drop"] += 1
            elif not agreement:
                stats["disagreement_drop"] += 1

        # Auto-bootstrap neutral examples without manual labeling.
        # This prevents the classifier from collapsing to only polarized labels.
        neutral_conf_ok = conf <= float(args.neutral_uncertain_conf_max)
        neutral_margin_ok = margin <= float(args.neutral_uncertain_margin_max)
        if (
            rule_tone == "neutral"
            and abs(rule_score) <= float(args.rule_neutral_max_abs_score)
            and (ml_label == "neutral" or neutral_conf_ok or neutral_margin_ok)
        ):
            push_row(
                "neutral",
                "rule_neutral",
                row_raw_id=raw_id,
                row_lang=lang,
                row_rule_tone=rule_tone,
                row_rule_score=rule_score,
                row_agreement=agreement,
                row_conf=conf,
                row_margin=margin,
                row_record=record,
            )
            stats["rule_neutral_added"] += 1
        elif rule_tone == "neutral":
            stats["rule_neutral_drop"] += 1

    deduped_buckets: dict[tuple[str, str], list[dict]] = {}
    for bucket, items in bucket_rows.items():
        seen = set()
        ranked = sorted(items, key=rank_row, reverse=True)
        deduped: list[dict] = []
        for item in ranked:
            key = item["dedupe_key"]
            if key in seen:
                continue
            seen.add(key)
            deduped.append(item)
            if len(deduped) >= int(args.max_per_bucket):
                break
        deduped_buckets[bucket] = deduped

    # Avoid neutral class collapse by limiting neutral volume per language
    # relative to polarized labels.
    langs = sorted({lang for (lang, _label) in deduped_buckets})
    for lang in langs:
        neutral_key = (lang, "neutral")
        neutral_rows = deduped_buckets.get(neutral_key, [])
        if not neutral_rows:
            continue
        critical_n = len(deduped_buckets.get((lang, "critical"), []))
        supportive_n = len(deduped_buckets.get((lang, "supportive"), []))
        polar_max = max(critical_n, supportive_n)
        neutral_cap = max(
            int(args.neutral_min_per_lang),
            int(round(float(args.neutral_to_polar_ratio) * float(polar_max))),
        )
        if len(neutral_rows) > neutral_cap:
            deduped_buckets[neutral_key] = neutral_rows[:neutral_cap]
            stats["neutral_downsampled"] += len(neutral_rows) - neutral_cap

    split_rows = {"train": [], "val": [], "test": []}
    for bucket in sorted(deduped_buckets):
        rows = deduped_buckets[bucket]
        total = len(rows)
        for index, item in enumerate(rows):
            split = split_for_index(index, total)
            split_rows[split].append(item)

    for split, rows in split_rows.items():
        write_jsonl(out_dir / f"{split}.jsonl", rows)

    manifest = {
        "inputs": {"records": str(args.records), "labels": str(args.labels)},
        "rows_input_records": len(records),
        "rows_input_labels": len(labels),
        "filters": {
            "min_conf": float(args.min_conf),
            "min_margin": float(args.min_margin),
            "high_conf_override": float(args.high_conf_override),
            "max_per_bucket": int(args.max_per_bucket),
            "rule_neutral_max_abs_score": float(args.rule_neutral_max_abs_score),
            "neutral_uncertain_conf_max": float(args.neutral_uncertain_conf_max),
            "neutral_uncertain_margin_max": float(args.neutral_uncertain_margin_max),
            "neutral_to_polar_ratio": float(args.neutral_to_polar_ratio),
            "neutral_min_per_lang": int(args.neutral_min_per_lang),
        },
        "drop_stats": dict(stats),
        "bucket_sizes": {
            f"{lang}:{label}": len(items)
            for (lang, label), items in sorted(deduped_buckets.items())
        },
        "split_sizes": {split: len(rows) for split, rows in split_rows.items()},
    }
    write_json(out_dir / "manifest.json", manifest)

    print(f"silver_dir={out_dir}")
    print(f"split_sizes={manifest['split_sizes']}")
    print(f"bucket_sizes={manifest['bucket_sizes']}")


if __name__ == "__main__":
    main()
