#!/usr/bin/env bash
set -euo pipefail

OUT_DIR_HOST="${1:-ingestor/ml_artifacts}"
OUT_DIR_CONTAINER="/app/${OUT_DIR_HOST}"
DAYS="${DAYS:-45}"
LIMIT="${LIMIT:-30000}"
MAX_PER_BUCKET="${MAX_PER_BUCKET:-1200}"
MIN_CONF="${MIN_CONF:-0.76}"
MIN_MARGIN="${MIN_MARGIN:-0.18}"
HIGH_CONF_OVERRIDE="${HIGH_CONF_OVERRIDE:-0.9}"
RULE_NEUTRAL_MAX_ABS_SCORE="${RULE_NEUTRAL_MAX_ABS_SCORE:-0.07}"
NEUTRAL_UNCERTAIN_CONF_MAX="${NEUTRAL_UNCERTAIN_CONF_MAX:-0.74}"
NEUTRAL_UNCERTAIN_MARGIN_MAX="${NEUTRAL_UNCERTAIN_MARGIN_MAX:-0.18}"
NEUTRAL_TO_POLAR_RATIO="${NEUTRAL_TO_POLAR_RATIO:-2.0}"
NEUTRAL_MIN_PER_LANG="${NEUTRAL_MIN_PER_LANG:-20}"
MODEL="${MODEL:-MoritzLaurer/mDeBERTa-v3-base-mnli-xnli}"
TRAIN_MODEL="${TRAIN_MODEL:-0}"
TRAIN_DATASET="${TRAIN_DATASET:-silver}"
TRAIN_EPOCHS="${TRAIN_EPOCHS:-6}"
TRAIN_OUT_DIR="${TRAIN_OUT_DIR:-models/tone_xlmr_v2}"

mkdir -p "${OUT_DIR_HOST}"

echo "[1/3] Benchmark export -> ${OUT_DIR_HOST}"
docker compose run --rm ingestor \
  python -m ingestor.ml.benchmark \
  --days "${DAYS}" \
  --limit "${LIMIT}" \
  --out-dir "${OUT_DIR_CONTAINER}"

echo "[2/3] Local auto-labeling"
docker compose run --rm ingestor \
  python -m ingestor.ml.auto_label_local \
  --input "${OUT_DIR_CONTAINER}/tone_records.jsonl" \
  --out-dir "${OUT_DIR_CONTAINER}" \
  --model "${MODEL}"

echo "[3/3] Build silver dataset"
docker compose run --rm ingestor \
  python -m ingestor.ml.build_silver \
  --records "${OUT_DIR_CONTAINER}/tone_records.jsonl" \
  --labels "${OUT_DIR_CONTAINER}/tone_ml_labels.jsonl" \
  --out-dir "${OUT_DIR_CONTAINER}/silver" \
  --max-per-bucket "${MAX_PER_BUCKET}" \
  --min-conf "${MIN_CONF}" \
  --min-margin "${MIN_MARGIN}" \
  --high-conf-override "${HIGH_CONF_OVERRIDE}" \
  --rule-neutral-max-abs-score "${RULE_NEUTRAL_MAX_ABS_SCORE}" \
  --neutral-uncertain-conf-max "${NEUTRAL_UNCERTAIN_CONF_MAX}" \
  --neutral-uncertain-margin-max "${NEUTRAL_UNCERTAIN_MARGIN_MAX}" \
  --neutral-to-polar-ratio "${NEUTRAL_TO_POLAR_RATIO}" \
  --neutral-min-per-lang "${NEUTRAL_MIN_PER_LANG}"

if [[ "${TRAIN_MODEL}" == "1" ]]; then
  echo "[4/4] Train local classifier on ${TRAIN_DATASET}"
  docker compose run --rm ingestor \
    python -m ingestor.ml.train_tone_model \
    --data-dir "${OUT_DIR_CONTAINER}/${TRAIN_DATASET}" \
    --out-dir "${OUT_DIR_CONTAINER}/${TRAIN_OUT_DIR}" \
    --epochs "${TRAIN_EPOCHS}"
fi

echo "Done. Artifacts in ${OUT_DIR_HOST}"
