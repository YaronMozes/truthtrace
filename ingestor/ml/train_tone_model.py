from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import (  # type: ignore
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from ingestor.ml.common import ensure_dir, read_jsonl, write_json

LABELS = ["critical", "neutral", "supportive"]
LABEL2ID = {label: idx for idx, label in enumerate(LABELS)}
ID2LABEL = {idx: label for label, idx in LABEL2ID.items()}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train local multilingual tone classifier.")
    ap.add_argument(
        "--data-dir",
        default="/app/ingestor/ml_artifacts/silver_model_only",
        help="Directory containing train/val/test JSONL files.",
    )
    ap.add_argument(
        "--out-dir",
        default="/app/ingestor/ml_artifacts/models/tone_xlmr",
        help="Model output directory.",
    )
    ap.add_argument("--model-name", default="distilbert-base-multilingual-cased")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-length", type=int, default=384)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--warmup-ratio", type=float, default=0.06)
    ap.add_argument(
        "--balanced-sampling",
        type=int,
        default=1,
        help="Use WeightedRandomSampler to rebalance minority classes in batches (1/0).",
    )
    return ap.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def encode_text(item: dict[str, Any]) -> str:
    lang = str(item.get("lang") or "en")
    title = str(item.get("title") or "")
    summary = str(item.get("summary") or "")
    return f"language: {lang}\ntitle: {title}\nsummary: {summary}".strip()


def load_split(path: Path) -> list[dict[str, Any]]:
    rows = read_jsonl(path)
    out: list[dict[str, Any]] = []
    for row in rows:
        label = str(row.get("label") or "").strip().lower()
        if label not in LABEL2ID:
            continue
        out.append(
            {
                "raw_id": int(row.get("raw_id")),
                "label": label,
                "label_id": LABEL2ID[label],
                "text": encode_text(row),
                "lang": str(row.get("lang") or "en"),
                "source": str(row.get("source") or ""),
            }
        )
    return out


class ToneDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tokenizer, max_length: int):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = self.rows[idx]
        encoded = self.tokenizer(
            item["text"],
            truncation=True,
            max_length=self.max_length,
        )
        return {
            "input_ids": torch.tensor(encoded["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(encoded["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(item["label_id"], dtype=torch.long),
        }


def compute_macro_metrics(predictions: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    total = max(len(labels), 1)
    accuracy = float((predictions == labels).sum()) / float(total)

    f1s = []
    out: dict[str, float] = {"accuracy": round(accuracy, 6)}
    for idx, label in ID2LABEL.items():
        tp = int(((predictions == idx) & (labels == idx)).sum())
        fp = int(((predictions == idx) & (labels != idx)).sum())
        fn = int(((predictions != idx) & (labels == idx)).sum())
        precision = float(tp) / float(tp + fp) if (tp + fp) > 0 else 0.0
        recall = float(tp) / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            (2.0 * precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        f1s.append(f1)
        out[f"f1_{label}"] = round(f1, 6)
        out[f"precision_{label}"] = round(precision, 6)
        out[f"recall_{label}"] = round(recall, 6)

    out["macro_f1"] = round(float(sum(f1s)) / float(len(f1s)), 6)
    return out


def per_lang_metrics(
    rows: list[dict[str, Any]],
    predictions: list[int],
) -> dict[str, dict[str, float]]:
    buckets: dict[str, list[tuple[int, int]]] = {}
    for row, pred in zip(rows, predictions, strict=False):
        lang = row["lang"]
        buckets.setdefault(lang, []).append((pred, int(row["label_id"])))

    out: dict[str, dict[str, float]] = {}
    for lang, pairs in sorted(buckets.items()):
        preds = np.array([pred for pred, _ in pairs], dtype=np.int64)
        labels = np.array([label for _, label in pairs], dtype=np.int64)
        out[lang] = compute_macro_metrics(preds, labels)
    return out


class WeightedTrainer(Trainer):
    def __init__(self, class_weights: torch.Tensor, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):  # type: ignore[override]
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss_fn = nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
        loss = loss_fn(logits, labels)
        return (loss, outputs) if return_outputs else loss


class BalancedWeightedTrainer(WeightedTrainer):
    def get_train_dataloader(self) -> DataLoader:  # type: ignore[override]
        if self.train_dataset is None:
            raise ValueError("Trainer: training requires a train_dataset.")

        if not hasattr(self.train_dataset, "rows"):
            return super().get_train_dataloader()

        rows = self.train_dataset.rows
        labels = [int(row["label_id"]) for row in rows]
        counts = Counter(labels)
        sample_weights = [1.0 / float(counts.get(label, 1)) for label in labels]
        sampler = WeightedRandomSampler(
            torch.tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights),
            replacement=True,
        )

        return DataLoader(
            self.train_dataset,
            batch_size=int(self.args.train_batch_size),
            sampler=sampler,
            collate_fn=self.data_collator,
            drop_last=bool(self.args.dataloader_drop_last),
            num_workers=int(self.args.dataloader_num_workers),
            pin_memory=bool(self.args.dataloader_pin_memory),
        )


def class_weights_from_rows(rows: list[dict[str, Any]]) -> torch.Tensor:
    counts = Counter(int(row["label_id"]) for row in rows)
    total = float(sum(counts.values()))
    weights = []
    for idx in range(len(LABELS)):
        count = float(counts.get(idx, 1))
        weights.append(total / (count * float(len(LABELS))))
    return torch.tensor(weights, dtype=torch.float32)


def main() -> None:
    args = parse_args()
    set_seed(int(args.seed))

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    train_rows = load_split(data_dir / "train.jsonl")
    val_rows = load_split(data_dir / "val.jsonl")
    test_rows = load_split(data_dir / "test.jsonl")
    if not train_rows or not val_rows or not test_rows:
        raise SystemExit("Missing or empty train/val/test splits.")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )

    train_ds = ToneDataset(train_rows, tokenizer, max_length=int(args.max_length))
    val_ds = ToneDataset(val_rows, tokenizer, max_length=int(args.max_length))
    test_ds = ToneDataset(test_rows, tokenizer, max_length=int(args.max_length))
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    class_weights = class_weights_from_rows(train_rows)

    def _compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        metrics = compute_macro_metrics(preds, labels)
        return {
            "eval_accuracy": metrics["accuracy"],
            "eval_macro_f1": metrics["macro_f1"],
        }

    train_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        overwrite_output_dir=True,
        num_train_epochs=float(args.epochs),
        learning_rate=float(args.lr),
        weight_decay=float(args.weight_decay),
        per_device_train_batch_size=int(args.batch_size),
        per_device_eval_batch_size=int(args.batch_size),
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=10,
        load_best_model_at_end=True,
        metric_for_best_model="eval_macro_f1",
        greater_is_better=True,
        warmup_ratio=float(args.warmup_ratio),
        report_to=[],
        seed=int(args.seed),
    )

    trainer_cls = BalancedWeightedTrainer if int(args.balanced_sampling) == 1 else WeightedTrainer
    trainer = trainer_cls(
        class_weights=class_weights,
        model=model,
        args=train_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
        tokenizer=tokenizer,
        compute_metrics=_compute_metrics,
    )

    trainer.train()

    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    pred_output = trainer.predict(test_ds)
    test_preds = np.argmax(pred_output.predictions, axis=-1)
    test_labels = np.array([int(item["label_id"]) for item in test_rows], dtype=np.int64)

    test_metrics = compute_macro_metrics(test_preds, test_labels)
    test_by_lang = per_lang_metrics(test_rows, list(test_preds))

    train_label_counts = Counter(row["label"] for row in train_rows)
    val_label_counts = Counter(row["label"] for row in val_rows)
    test_label_counts = Counter(row["label"] for row in test_rows)

    metrics_payload = {
        "model_name": args.model_name,
        "output_dir": str(out_dir),
        "train_size": len(train_rows),
        "val_size": len(val_rows),
        "test_size": len(test_rows),
        "train_label_counts": dict(sorted(train_label_counts.items())),
        "val_label_counts": dict(sorted(val_label_counts.items())),
        "test_label_counts": dict(sorted(test_label_counts.items())),
        "test_metrics": test_metrics,
        "test_metrics_by_lang": test_by_lang,
        "config": {
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "max_length": int(args.max_length),
            "seed": int(args.seed),
            "warmup_ratio": float(args.warmup_ratio),
            "balanced_sampling": int(args.balanced_sampling),
        },
    }
    write_json(out_dir / "metrics.json", metrics_payload)
    write_json(
        out_dir / "labels.json",
        {"labels": LABELS, "label2id": LABEL2ID, "id2label": ID2LABEL},
    )

    print(f"model_saved={out_dir}")
    print(f"test_macro_f1={test_metrics['macro_f1']}")
    print(f"test_accuracy={test_metrics['accuracy']}")
    print(f"test_metrics_by_lang={json.dumps(test_by_lang, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
