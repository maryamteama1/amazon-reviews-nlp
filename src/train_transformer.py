from __future__ import annotations

import argparse
import os
import shutil

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

STARS = np.arange(1, 6, dtype=float)





def softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(-1, keepdims=True)


def expected_rating(probs: np.ndarray) -> np.ndarray:
    """r_hat = sum_k k * P(k | text)  (probs shape: [n, 5])."""
    return probs @ STARS


def rating_residual(rating, r_hat) -> np.ndarray:
    """delta = |r - r_hat|"""
    return np.abs(np.asarray(rating, dtype=float) - np.asarray(r_hat, dtype=float))
def fusion_text(rating, headline, text) -> str:
    """Track B input. Rating + headline come FIRST so truncation only ever cuts the end of the body."""
    headline = "" if pd.isna(headline) else str(headline)
    return f"Rating: {int(rating)}/5 | Headline: {headline} | Review: {text}"


def expected_calibration_error(y_true, p, n_bins: int = 10) -> float:
    """ECE: weighted average of |observed frequency - mean predicted prob| over probability bins."""
    y_true, p = np.asarray(y_true, dtype=float), np.asarray(p, dtype=float)
    bin_ids = np.digitize(p, np.linspace(0, 1, n_bins + 1)[1:-1])
    ece = 0.0
    for b in range(n_bins):
        m = bin_ids == b
        if m.any():
            ece += m.mean() * abs(y_true[m].mean() - p[m].mean())
    return float(ece)





def _make_ds(texts, labels, tok, max_len: int) -> Dataset:
    ds = Dataset.from_dict({"text": [str(t) for t in texts], "labels": [int(l) for l in labels]})
    return ds.map(lambda b: tok(b["text"], truncation=True, max_length=max_len),
                  batched=True, remove_columns=["text"])


def _fit(model_name, train_ds, val_ds, tok, num_labels, out_dir, compute_metrics,
         best_metric, greater_is_better, epochs, batch, lr, seed):
    os.makedirs(out_dir, exist_ok=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)
    args = TrainingArguments(
        output_dir=os.path.join(out_dir, "ckpt"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch,
        per_device_eval_batch_size=batch * 2,
        learning_rate=lr,
        weight_decay=0.01,
        warmup_ratio=0.06,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model=best_metric,
        greater_is_better=greater_is_better,
        fp16=torch.cuda.is_available(),
        logging_steps=100,
        report_to="none",
        seed=seed,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=DataCollatorWithPadding(tok), compute_metrics=compute_metrics)
    trainer.train()
    final_dir = os.path.join(out_dir, "model")
    trainer.save_model(final_dir)
    tok.save_pretrained(final_dir)
    shutil.rmtree(os.path.join(out_dir, "ckpt"), ignore_errors=True)
    return final_dir, trainer.evaluate()

def _metrics_track_a(p):
    probs = softmax(p.predictions)
    y = p.label_ids + 1
    r_hat = expected_rating(probs)
    return {"mae": float(np.mean(np.abs(r_hat - y))),
            "accuracy": accuracy_score(p.label_ids, probs.argmax(-1)),
            "macro_f1": f1_score(p.label_ids, probs.argmax(-1), average="macro")}

def train_track_a(train_df: pd.DataFrame, val_df: pd.DataFrame, out_dir: str,
                  model_name: str = "roberta-base", epochs: int = 2, batch: int = 16,
                  lr: float = 2e-5, max_len: int = 192, seed: int = 42):
    """train_df / val_df need columns: text, rating (1..5). Best checkpoint = lowest validation MAE."""
    tok = AutoTokenizer.from_pretrained(model_name)
    tr = _make_ds(train_df["text"], train_df["rating"] - 1, tok, max_len)
    va = _make_ds(val_df["text"], val_df["rating"] - 1, tok, max_len)
    return _fit(model_name, tr, va, tok, 5, out_dir, _metrics_track_a,
                best_metric="mae", greater_is_better=False,
                epochs=epochs, batch=batch, lr=lr, seed=seed)

def _metrics_track_b(p):
    probs = softmax(p.predictions)
    pred = probs.argmax(-1)
    return {"macro_f1": f1_score(p.label_ids, pred, average="macro"),
            "roc_auc": roc_auc_score(p.label_ids, probs[:, 1]),
            "accuracy": accuracy_score(p.label_ids, pred)}

def build_fusion_texts(df: pd.DataFrame) -> list[str]:
    return [fusion_text(r, h, t) for r, h, t in zip(df["rating"], df["headline"], df["text"])]

def train_track_b(train_df: pd.DataFrame, val_df: pd.DataFrame, out_dir: str,
                  model_name: str = "roberta-base", epochs: int = 2, batch: int = 16,
                  lr: float = 2e-5, max_len: int = 256, seed: int = 42):
    """train_df / val_df need columns: text, headline, rating, label. Best checkpoint = highest validation macro-F1."""
    tok = AutoTokenizer.from_pretrained(model_name)
    tr = _make_ds(build_fusion_texts(train_df), train_df["label"], tok, max_len)
    va = _make_ds(build_fusion_texts(val_df), val_df["label"], tok, max_len)
    return _fit(model_name, tr, va, tok, 2, out_dir, _metrics_track_b,
                best_metric="macro_f1", greater_is_better=True,
                epochs=epochs, batch=batch, lr=lr, seed=seed)

@torch.no_grad()
def predict_probs(model_dir: str, texts, max_len: int = 256, batch_size: int = 64) -> np.ndarray:
    """Return class probabilities [n, num_labels]. Sorts by length so padding is minimal."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
    if device == "cuda":
        model.half()
    texts = [str(t) for t in texts]
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), model.config.num_labels), dtype=np.float32)
    for i in range(0, len(texts), batch_size):
        ids = order[i:i + batch_size]
        enc = tok([texts[j] for j in ids], truncation=True, max_length=max_len,
                  padding=True, return_tensors="pt").to(device)
        out[ids] = softmax(model(**enc).logits.float().cpu().numpy())
    return out

def score_track_a(model_dir: str, df: pd.DataFrame, max_len: int = 192) -> pd.DataFrame:
    """Adds r_hat and delta columns (df needs text, rating)."""
    probs = predict_probs(model_dir, df["text"], max_len=max_len)
    out = df.copy()
    out["r_hat"] = expected_rating(probs)
    out["delta"] = rating_residual(out["rating"], out["r_hat"])
    return out

def score_track_b(model_dir: str, df: pd.DataFrame, max_len: int = 256) -> np.ndarray:
    """P(contradiction) for each row (df needs text, headline, rating)."""
    return predict_probs(model_dir, build_fusion_texts(df), max_len=max_len)[:, 1]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=["a", "b"], required=True)
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="roberta-base")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max_len", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    if a.track == "a":
        tr = pd.read_csv(os.path.join(a.data, "clean_train.csv"))
        va = pd.read_csv(os.path.join(a.data, "clean_val.csv"))
        path, metrics = train_track_a(tr, va, a.out, a.model, a.epochs, a.batch, a.lr, a.max_len or 192, a.seed)
    else:
        tr = pd.read_csv(os.path.join(a.data, "synthetic_train.csv"))
        va = pd.read_csv(os.path.join(a.data, "synthetic_val.csv"))
        path, metrics = train_track_b(tr, va, a.out, a.model, a.epochs, a.batch, a.lr, a.max_len or 256, a.seed)
    print("saved:", path)
    print(metrics)

if __name__ == "__main__":
    main()
