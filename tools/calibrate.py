"""
Calibration utility: computes ECE and Brier score and finds a temperature
scaling parameter T by grid search to minimize negative log-likelihood.
It uses `outputs/inference_results.json` (if present) which should contain
predicted probabilities and true labels.

Saves `models/calibration.json` with the found temperature.
"""

import json
import math
import os
from pathlib import Path
import numpy as np
from typing import List

ROOT = Path(__file__).resolve().parents[1]
INF_PATH = ROOT / "outputs" / "inference_results.json"
OUT_PATH = ROOT / "models" / "calibration.json"

EPS = 1e-12


def softmax(logits: np.ndarray) -> np.ndarray:
    ex = np.exp(logits - np.max(logits))
    return ex / ex.sum()


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    # probs: (n_samples, n_classes) -- use max prob per sample
    preds = np.argmax(probs, axis=1)
    confidences = probs.max(axis=1)
    accuracies = (preds == labels).astype(float)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i+1]
        mask = (confidences > lo) & (confidences <= hi)
        if mask.sum() == 0:
            continue
        acc_in_bin = accuracies[mask].mean()
        conf_in_bin = confidences[mask].mean()
        ece += (mask.sum() / len(probs)) * abs(acc_in_bin - conf_in_bin)
    return float(ece)


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    n = len(labels)
    num_classes = probs.shape[1]
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(n), labels] = 1.0
    return float(((probs - one_hot) ** 2).sum() / n)


def nll(probs: np.ndarray, labels: np.ndarray) -> float:
    n = len(labels)
    p = np.clip(probs[np.arange(n), labels], EPS, 1.0)
    return float(-np.log(p).mean())


def load_inference_results(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Inference results not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    labels = []
    probs_list = []
    for rec in data:
        tl = rec.get("true_label")
        if tl is None:
            continue
        # map label name to index
        label_idx = None
        # LABEL_NAMES imported from config if available
        try:
            from config import LABEL2ID
            label_idx = LABEL2ID.get(tl, None)
        except Exception:
            # fallback to a simple mapping
            label_idx = 0
        if label_idx is None:
            continue
        labels.append(label_idx)
        probs = rec.get("all_probs")
        if probs is None:
            # skip
            continue
        # ensure ordering matches LABEL2ID
        try:
            ordered = [probs[k] for k in sorted(probs.keys(), key=lambda x: LABEL2ID[x])]
        except Exception:
            ordered = list(probs.values())
        probs_list.append(ordered)
    return np.array(labels, dtype=int), np.array(probs_list, dtype=float)


def find_best_temperature(probs: np.ndarray, labels: np.ndarray):
    # Use grid search over T in logspace
    logits = np.log(np.clip(probs, EPS, 1.0))
    best_t = 1.0
    best_nll = nll(probs, labels)
    grid = np.concatenate([
        np.linspace(0.5, 1.5, 21),
        np.linspace(1.6, 5.0, 35)
    ])
    for t in grid:
        scaled = np.exp(logits / float(t))
        scaled = scaled / np.sum(scaled, axis=1, keepdims=True)
        val_nll = nll(scaled, labels)
        if val_nll < best_nll:
            best_nll = val_nll
            best_t = float(t)
    return best_t, best_nll


def main():
    print("Calibration utility — loading inference results...")
    labels, probs = load_inference_results(INF_PATH)
    if len(labels) == 0:
        print("No labeled inference results found. Aborting.")
        return
    print(f"Samples: {len(labels)} Classes: {probs.shape[1]}")

    base_ece = compute_ece(probs, labels)
    base_brier = brier_score(probs, labels)
    base_nll = nll(probs, labels)
    print(f"Base  NLL: {base_nll:.4f} | Brier: {base_brier:.4f} | ECE: {base_ece:.4f}")

    T, tuned_nll = find_best_temperature(probs, labels)
    print(f"Best temperature T={T:.3f} | NLL={tuned_nll:.4f}")

    logits = np.log(np.clip(probs, EPS, 1.0))
    scaled = np.exp(logits / float(T))
    scaled = scaled / np.sum(scaled, axis=1, keepdims=True)

    post_ece = compute_ece(scaled, labels)
    post_brier = brier_score(scaled, labels)
    print(f"Post  NLL: {nll(scaled, labels):.4f} | Brier: {post_brier:.4f} | ECE: {post_ece:.4f}")

    os.makedirs(OUT_PATH.parent, exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as fh:
        json.dump({"temperature": T}, fh, indent=2)
    print(f"Saved calibration to {OUT_PATH}")


if __name__ == "__main__":
    main()
