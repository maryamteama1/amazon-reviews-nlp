import html
import json
import math
import os
import re

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

STARS = np.array([1.0, 2.0, 3.0, 4.0, 5.0])


def light_clean(text):
    # tanzef el nas men html
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return ""
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>|http\S+|www\.\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def softmax(logits):
    # ta7wel logits le e7temalat
    exps = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    return exps / np.sum(exps, axis=-1, keepdims=True)


def build_fusion_text(rating, headline, text, template=None):
    # tagheez nas el fusion
    if template is None:
        template = "Rating: {r}/5 | Headline: {h} | Review: {t}"
    return template.format(r=int(rating), h=light_clean(headline), t=light_clean(text))


def compute_hybrid_risk(delta, p_b, params):
    # damg track A w B
    scale = float(params.get("delta_scale", 4.0))
    x1 = max(0.0, min(float(delta), scale)) / scale
    p = max(1e-4, min(float(p_b), 1.0 - 1e-4))
    x2 = math.log(p / (1.0 - p))
    coef = params["hybrid_coef"]
    z = float(coef[0]) * x1 + float(coef[1]) * x2 + float(params["hybrid_intercept"])
    z = max(-50.0, min(50.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def explain_contradiction(rating, r_hat, p_b, delta, tau_a, thr_b, is_contradiction=False):
    # ta7ded no3 el tanaqod
    r = int(rating)
    if delta >= tau_a and r > r_hat:
        return "High rating, negative text", f"User gave {r} stars, but text looks like {r_hat:.2f} stars (gap = {delta:.2f})."
    if delta >= tau_a and r < r_hat:
        return "Low rating, positive text", f"User gave {r} stars, but text looks like {r_hat:.2f} stars (gap = {delta:.2f})."
    if p_b >= thr_b:
        return "Headline-body / contextual conflict", f"Fusion model flagged a headline-body or contextual conflict (score = {p_b:.2f})."
    if is_contradiction:
        return "Mild combined mismatch", f"Combined signals crossed threshold (expected {r_hat:.2f} stars, fusion = {p_b:.2f})."
    return "Consistent", f"User rating ({r} stars) agrees with review text (expected {r_hat:.2f} stars)."


class ContradictionDetector:
    def __init__(self, models_dir="models", track_a_dir=None, track_b_dir=None, params_path=None, device=None):
        # ta7mel el models el mt3lma
        track_a_dir = track_a_dir or os.path.join(models_dir, "trackA", "model")
        track_b_dir = track_b_dir or os.path.join(models_dir, "trackB", "model")
        params_path = params_path or os.path.join(models_dir, "hybrid_params.json")

        with open(params_path, "r", encoding="utf-8") as f:
            self.params = json.load(f)

        self.tau_a = float(self.params["tau_a"])
        self.thr_b = float(self.params["thr_b"])
        self.thr_hybrid = float(self.params["thr_hybrid"])
        self.max_len_a = int(self.params.get("max_len_a", 192))
        self.max_len_b = int(self.params.get("max_len_b", 256))
        self.fusion_template = self.params.get("fusion_template", "Rating: {r}/5 | Headline: {h} | Review: {t}")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tok_a = AutoTokenizer.from_pretrained(track_a_dir)
        self.model_a = AutoModelForSequenceClassification.from_pretrained(track_a_dir).to(self.device).eval()
        self.tok_b = AutoTokenizer.from_pretrained(track_b_dir)
        self.model_b = AutoModelForSequenceClassification.from_pretrained(track_b_dir).to(self.device).eval()

    def _run_model(self, tokenizer, model, texts, max_len, batch_size=64):
        if len(texts) == 0:
            return np.zeros((0, model.config.num_labels), dtype=np.float32)

        all_probs = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                enc = tokenizer(texts[i : i + batch_size], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
                enc = {k: v.to(self.device) for k, v in enc.items()}
                all_probs.append(softmax(model(**enc).logits.float().cpu().numpy()))
        return np.vstack(all_probs)

    def predict(self, rating, text, headline=""):
        # tawaqo3 le review wa7ed
        body = light_clean(text)
        fusion = build_fusion_text(rating, headline, body, self.fusion_template)

        probs_a = self._run_model(self.tok_a, self.model_a, [body], self.max_len_a, batch_size=1)
        r_hat = float(np.dot(probs_a[0], STARS))
        # 7sab far2 el rating
        delta = abs(float(rating) - r_hat)

        probs_b = self._run_model(self.tok_b, self.model_b, [fusion], self.max_len_b, batch_size=1)
        p_b = float(probs_b[0][1])

        risk = compute_hybrid_risk(delta, p_b, self.params)
        is_flag = bool(risk >= self.thr_hybrid)
        pattern, reason = explain_contradiction(rating, r_hat, p_b, delta, self.tau_a, self.thr_b, is_flag)

        return {
            "rating": int(rating),
            "expected_rating": round(r_hat, 4),
            "delta": round(delta, 4),
            "track_b_prob": round(p_b, 4),
            "risk_score": round(risk, 4),
            "is_contradiction": is_flag,
            "pattern": pattern,
            "explanation": reason,
        }

    def predict_batch(self, df, rating_col=None, text_col=None, headline_col=None, batch_size=64):
        # tawaqo3 le DataFrame kamel
        rating_col = rating_col or ("rating" if "rating" in df.columns else "Score")
        if text_col is None:
            text_col = next((c for c in ["light_clean_text", "text", "Text"] if c in df.columns), "Text")
        if headline_col is None:
            headline_col = next((c for c in ["headline", "Summary"] if c in df.columns), None)

        out = df.copy()
        cols = ["r_hat", "delta", "p_b", "risk", "flagged", "pattern", "explanation"]
        if len(out) == 0:
            for c in cols:
                out[c] = []
            return out

        ratings = out[rating_col].tolist()
        texts = out[text_col].tolist()
        heads = out[headline_col].tolist() if headline_col and headline_col in out.columns else [""] * len(out)

        bodies, fusions = [], []
        for i in range(len(out)):
            body = light_clean(texts[i])
            bodies.append(body)
            fusions.append(build_fusion_text(ratings[i], heads[i], body, self.fusion_template))

        probs_a = self._run_model(self.tok_a, self.model_a, bodies, self.max_len_a, batch_size=batch_size)
        probs_b = self._run_model(self.tok_b, self.model_b, fusions, self.max_len_b, batch_size=batch_size)

        results = {c: [] for c in cols}
        for i in range(len(out)):
            r_hat = float(np.dot(probs_a[i], STARS))
            delta = abs(float(ratings[i]) - r_hat)
            p_b = float(probs_b[i][1])
            risk = compute_hybrid_risk(delta, p_b, self.params)
            is_flag = bool(risk >= self.thr_hybrid)
            pattern, reason = explain_contradiction(ratings[i], r_hat, p_b, delta, self.tau_a, self.thr_b, is_flag)
            for k, v in zip(cols, [r_hat, delta, p_b, risk, is_flag, pattern, reason]):
                results[k].append(v)

        for c in cols:
            out[c] = results[c]
        return out
