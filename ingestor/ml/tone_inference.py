from __future__ import annotations

import os
from pathlib import Path
from typing import Any

try:
    from ingestor.israel_analysis_utils import normalize_tone_label
except ModuleNotFoundError:
    from israel_analysis_utils import normalize_tone_label  # type: ignore

_MODEL: Any = None
_MODEL_READY = False
_MODEL_DISABLED = False
_MODEL_ERROR: str | None = None


def _candidate_model_dir() -> str:
    env_path = (os.getenv("TONE_MODEL_DIR") or "").strip()
    if env_path:
        return env_path
    for default_path in (
        "/app/ingestor/ml_artifacts/models/tone_xlmr_v2",
        "/app/ingestor/ml_artifacts/models/tone_xlmr",
    ):
        if Path(default_path).is_dir():
            return default_path
    return ""


def _build_text(title: str, summary: str, lang: str) -> str:
    return (
        f"language: {lang}\n"
        f"title: {title or ''}\n"
        f"summary: {summary or ''}"
    ).strip()


def _load_model() -> Any:
    global _MODEL, _MODEL_READY, _MODEL_DISABLED, _MODEL_ERROR

    if _MODEL_READY:
        return _MODEL
    if _MODEL_DISABLED:
        return None

    model_dir = _candidate_model_dir()
    if not model_dir:
        _MODEL_DISABLED = True
        return None

    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except Exception as exc:  # pragma: no cover - optional dependency
        _MODEL_DISABLED = True
        _MODEL_ERROR = f"missing_dependency:{exc}"
        return None

    try:
        device = "cpu"
        wants_gpu = (os.getenv("TONE_MODEL_DEVICE") or "").strip().lower() in {
            "cuda",
            "gpu",
        }
        if wants_gpu and torch.cuda.is_available():
            device = "cuda"
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        model.to(device)
        model.eval()
        _MODEL = {
            "tokenizer": tokenizer,
            "model": model,
            "device": device,
            "max_length": int(os.getenv("TONE_MODEL_MAX_LENGTH", "384")),
            "id2label": {
                int(k): str(v)
                for k, v in dict(getattr(model.config, "id2label", {}) or {}).items()
            },
            "torch": torch,
        }
        _MODEL_READY = True
        return _MODEL
    except Exception as exc:  # pragma: no cover - optional dependency
        _MODEL_DISABLED = True
        _MODEL_ERROR = f"load_failed:{exc}"
        return None


def model_status() -> dict[str, Any]:
    model = _load_model()
    if model:
        return {"enabled": True, "error": None}
    return {"enabled": False, "error": _MODEL_ERROR}


def predict_tone_model(title: str, summary: str, lang: str) -> dict[str, Any] | None:
    payload = _load_model()
    if not payload:
        return None

    torch = payload["torch"]
    tokenizer = payload["tokenizer"]
    model = payload["model"]
    device = payload["device"]
    max_length = int(payload["max_length"])
    id2label = payload["id2label"]

    text = _build_text(title=title or "", summary=summary or "", lang=lang or "en")
    inputs = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits[0]
        probs = torch.softmax(logits, dim=-1).detach().cpu().tolist()

    ranked = sorted(
        [(idx, float(score)) for idx, score in enumerate(probs)],
        key=lambda item: item[1],
        reverse=True,
    )
    if not ranked:
        return None

    top_idx, top_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    raw_label = str(id2label.get(int(top_idx), f"LABEL_{top_idx}"))
    label = normalize_tone_label(raw_label)

    return {
        "label": label,
        "raw_label": raw_label,
        "confidence": round(top_score, 6),
        "margin": round(top_score - second_score, 6),
        "scores": {
            normalize_tone_label(str(id2label.get(i, f"LABEL_{i}"))): round(float(score), 6)
            for i, score in enumerate(probs)
        },
    }
