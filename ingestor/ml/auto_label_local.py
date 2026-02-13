from __future__ import annotations

import argparse
from pathlib import Path

from ingestor.ml.common import ensure_dir, read_jsonl, write_json, write_jsonl

DEFAULT_MODEL = "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli"
ZERO_SHOT_LABELS = [
    "critical toward Israel",
    "neutral toward Israel",
    "supportive of Israel",
]
LABEL_MAP = {
    "critical toward Israel": "critical",
    "neutral toward Israel": "neutral",
    "supportive of Israel": "supportive",
}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Local zero-shot stance auto-labeler (no paid API required)."
    )
    ap.add_argument(
        "--input",
        default="/tmp/truthtrace_ml/tone_records.jsonl",
        help="Input records JSONL from ingestor.ml.benchmark.",
    )
    ap.add_argument(
        "--out-dir",
        default="/tmp/truthtrace_ml",
        help="Output directory for auto-label files.",
    )
    ap.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model id.")
    ap.add_argument("--batch-size", type=int, default=8, help="Inference batch size.")
    ap.add_argument(
        "--max-chars",
        type=int,
        default=1800,
        help="Max text chars per record for local inference.",
    )
    ap.add_argument(
        "--device",
        type=int,
        default=-1,
        help="HF pipeline device: -1 CPU, >=0 GPU index.",
    )
    return ap.parse_args()


def build_text(item: dict, max_chars: int) -> str:
    title = str(item.get("title") or "")
    summary = str(item.get("summary") or "")
    text = f"{title}\n\n{summary}".strip()
    return text[:max_chars]


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    try:
        from transformers import pipeline  # type: ignore
    except Exception as exc:  # pragma: no cover - dependency guard
        raise SystemExit(
            "Missing optional dependency 'transformers'. "
            "Install local ML deps first, then retry."
        ) from exc

    records = read_jsonl(Path(args.input))
    if not records:
        raise SystemExit("No records found. Run ingestor.ml.benchmark first.")

    classifier = pipeline(
        "zero-shot-classification",
        model=args.model,
        device=int(args.device),
    )

    rows_out: list[dict] = []
    total = len(records)

    for i in range(0, total, int(args.batch_size)):
        chunk = records[i : i + int(args.batch_size)]
        texts = [build_text(item, max_chars=int(args.max_chars)) for item in chunk]
        results = classifier(
            texts,
            candidate_labels=ZERO_SHOT_LABELS,
            multi_label=False,
            truncation=True,
        )
        if isinstance(results, dict):
            results = [results]

        for item, result in zip(chunk, results, strict=False):
            labels = [str(x) for x in result.get("labels", [])]
            scores = [float(x) for x in result.get("scores", [])]
            if not labels or not scores:
                continue
            top_label = labels[0]
            top_score = scores[0]
            second_score = scores[1] if len(scores) > 1 else 0.0
            rows_out.append(
                {
                    "raw_id": int(item["raw_id"]),
                    "lang": str(item.get("lang") or ""),
                    "rule_tone": str(item.get("tone") or "neutral"),
                    "ml_label": LABEL_MAP.get(top_label, "neutral"),
                    "ml_label_raw": top_label,
                    "ml_confidence": round(top_score, 6),
                    "ml_margin": round(top_score - second_score, 6),
                    "published_at": item.get("published_at"),
                    "source": item.get("source"),
                }
            )

        if (i + len(chunk)) % 200 == 0 or (i + len(chunk)) >= total:
            print(f"labeled={min(i + len(chunk), total)}/{total}")

    labels_path = out_dir / "tone_ml_labels.jsonl"
    meta_path = out_dir / "tone_ml_labels_meta.json"
    write_jsonl(labels_path, rows_out)
    write_json(
        meta_path,
        {
            "model": args.model,
            "rows_input": len(records),
            "rows_labeled": len(rows_out),
            "candidate_labels": ZERO_SHOT_LABELS,
        },
    )

    print(f"labels={labels_path}")
    print(f"meta={meta_path}")
    print(f"rows_labeled={len(rows_out)}")


if __name__ == "__main__":
    main()
