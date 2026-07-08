# modules/evaluation.py

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    roc_auc_score
)
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from typing import Dict, List
from loguru import logger

import sys
sys.path.append("..")
from config import *


# ── 1. METRICS ────────────────────────────────────

def compute_metrics(
    y_true:  list,
    y_pred:  list,
    y_proba: np.ndarray = None
) -> Dict:
    """Compute all evaluation metrics."""

    metrics = {
        "accuracy":        round(accuracy_score(y_true, y_pred), 4),
        "precision_macro": round(precision_score(
            y_true, y_pred, average="macro", zero_division=0), 4),
        "recall_macro":    round(recall_score(
            y_true, y_pred, average="macro", zero_division=0), 4),
        "f1_macro":        round(f1_score(
            y_true, y_pred, average="macro", zero_division=0), 4),
        "f1_weighted":     round(f1_score(
            y_true, y_pred, average="weighted", zero_division=0), 4),
    }

    # Per-class F1
    labels = list(range(len(LABEL_NAMES)))
    per_class = f1_score(
        y_true, y_pred, labels=labels, average=None,
        zero_division=0
    )
    for i, name in enumerate(LABEL_NAMES):
        metrics[f"f1_{name.lower()}"] = round(
            float(per_class[i]), 4
        )

    # AUC-ROC
    if y_proba is not None:
        try:
            present_labels = np.unique(y_true).astype(int)
            if len(present_labels) < 2:
                raise ValueError(
                    "Need at least two classes in y_true to compute AUC-ROC"
                )
            y_score = y_proba[:, present_labels]
            auc = roc_auc_score(
                y_true,
                y_score,
                labels=present_labels,
                multi_class="ovr",
                average="macro"
            )
            metrics["auc_roc"] = round(auc, 4)
        except Exception as e:
            logger.warning(f"AUC-ROC failed: {e}")
            metrics["auc_roc"] = None

    return metrics


def print_report(
    y_true: list,
    y_pred: list,
    title:  str = "Model"
) -> str:
    """Print full sklearn classification report."""
    report = classification_report(
        y_true, y_pred,
        labels=list(range(len(LABEL_NAMES))),
        target_names=LABEL_NAMES,
        zero_division=0
    )
    logger.info(f"\n{'='*50}\n{title}\n{'='*50}\n{report}")
    return report


# ── 2. CONFUSION MATRIX ───────────────────────────

def plot_confusion_matrix(
    y_true:     list,
    y_pred:     list,
    model_name: str = "MINDSCAN",
    save_path:  str = "outputs/confusion_matrix.png"
) -> str:
    """Plot raw + normalized confusion matrix side by side."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    cm      = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, data, title, fmt in zip(
        axes,
        [cm, cm_norm],
        [f"{model_name} — Counts", f"{model_name} — Normalized"],
        ["d", ".2f"]
    ):
        sns.heatmap(
            data,
            annot=True, fmt=fmt,
            cmap="Blues",
            xticklabels=LABEL_NAMES,
            yticklabels=LABEL_NAMES,
            ax=ax,
            linewidths=0.5,
            linecolor="white"
        )
        ax.set_xlabel("Predicted", fontsize=11)
        ax.set_ylabel("True",      fontsize=11)
        ax.set_title(title, fontsize=12, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Confusion matrix saved: {save_path}")
    return save_path


# ── 3. BASELINE MODELS ────────────────────────────

class BaselineEvaluator:
    """
    Trains and evaluates baseline models:
    1. Logistic Regression  (TF-IDF)
    2. LinearSVC            (TF-IDF)
    """

    def __init__(
        self,
        train_texts:  List[str],
        train_labels: List[int],
        test_texts:   List[str],
        test_labels:  List[int]
    ):
        self.train_labels = train_labels
        self.test_labels  = test_labels

        self.tfidf   = TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            strip_accents="unicode"
        )
        self.X_train = self.tfidf.fit_transform(train_texts)
        self.X_test  = self.tfidf.transform(test_texts)
        logger.info("TF-IDF features built.")

    def run_logistic_regression(self) -> Dict:
        logger.info("Running Logistic Regression...")
        clf = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=1.0,
            random_state=SEED,
        )
        clf.fit(self.X_train, self.train_labels)
        preds  = clf.predict(self.X_test)
        probas = clf.predict_proba(self.X_test)

        metrics         = compute_metrics(
            self.test_labels, preds, probas
        )
        metrics["model"] = "Logistic Regression"
        logger.info(f"LR  F1 macro: {metrics['f1_macro']}")
        return metrics

    def run_linear_svc(self) -> Dict:
        logger.info("Running LinearSVC...")
        clf = LinearSVC(
            max_iter=2000,
            class_weight="balanced",
            C=1.0,
            random_state=SEED
        )
        clf.fit(self.X_train, self.train_labels)
        preds = clf.predict(self.X_test)

        metrics          = compute_metrics(self.test_labels, preds)
        metrics["model"] = "LinearSVC"
        logger.info(f"SVC F1 macro: {metrics['f1_macro']}")
        return metrics

    def run_all(self) -> pd.DataFrame:
        results = [
            self.run_logistic_regression(),
            self.run_linear_svc(),
        ]
        df = pd.DataFrame(results).set_index("model")
        return df


# ── 4. BILSTM BASELINE ────────────────────────────

import torch
import torch.nn as nn

class BiLSTMClassifier(nn.Module):
    """BiLSTM baseline for comparison with BioBERT."""

    def __init__(
        self,
        vocab_size:  int = 10000,
        embed_dim:   int = 128,
        hidden_dim:  int = 256,
        num_classes: int = NUM_LABELS
    ):
        super().__init__()
        self.embed = nn.Embedding(
            vocab_size, embed_dim, padding_idx=0
        )
        self.lstm  = nn.LSTM(
            embed_dim, hidden_dim,
            batch_first=True,
            bidirectional=True,
            num_layers=2,
            dropout=0.3
        )
        self.drop  = nn.Dropout(0.4)
        self.fc    = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        emb              = self.embed(x)
        _, (hn, _)       = self.lstm(emb)
        # Concat final hidden from both directions
        hidden           = torch.cat([hn[-2], hn[-1]], dim=1)
        return self.fc(self.drop(hidden))


# ── 5. CROSS-VALIDATION ───────────────────────────

def cross_validate(
    texts:    List[str],
    labels:   List[int],
    n_splits: int = 5
) -> Dict:
    """
    Stratified cross-validation on Logistic Regression baseline.
    """
    label_counts = np.bincount(labels)
    min_class_count = int(label_counts[label_counts > 0].min())
    valid_splits = min(n_splits, min_class_count)

    if valid_splits < 2:
        raise ValueError(
            "Not enough class members to perform stratified cross-validation. "
            "Each class must have at least two samples."
        )

    if valid_splits != n_splits:
        logger.warning(
            "Requested %d splits but the smallest class has only %d samples. "
            "Using %d folds instead.",
            n_splits, min_class_count, valid_splits
        )

    logger.info(f"Running {valid_splits}-fold CV...")

    skf    = StratifiedKFold(
        n_splits=valid_splits, shuffle=True, random_state=SEED
    )
    scores = []

    for fold, (tr_idx, vl_idx) in enumerate(
        skf.split(texts, labels)
    ):
        X_tr = [texts[i] for i in tr_idx]
        X_vl = [texts[i] for i in vl_idx]
        y_tr = [labels[i] for i in tr_idx]
        y_vl = [labels[i] for i in vl_idx]

        tfidf = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            sublinear_tf=True
        )
        Xtr = tfidf.fit_transform(X_tr)
        Xvl = tfidf.transform(X_vl)

        clf = LogisticRegression(
            max_iter=500,
            class_weight="balanced",
            random_state=SEED
        )
        clf.fit(Xtr, y_tr)
        preds = clf.predict(Xvl)
        f1    = f1_score(
            y_vl, preds, average="macro", zero_division=0
        )
        scores.append(f1)
        logger.info(f"  Fold {fold+1}: F1 = {f1:.4f}")

    result = {
        "mean_f1":   round(float(np.mean(scores)), 4),
        "std_f1":    round(float(np.std(scores)),  4),
        "all_folds": [round(s, 4) for s in scores]
    }
    logger.info(
        f"CV Result: {result['mean_f1']} ± {result['std_f1']}"
    )
    return result


# ── 6. MODEL COMPARISON PLOT ──────────────────────

def plot_comparison(
    results:   Dict[str, Dict],
    save_path: str = "outputs/model_comparison.png"
) -> str:
    """
    Grouped bar chart:
    F1 Macro + Accuracy for all models.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    models   = list(results.keys())
    f1_vals  = [results[m].get("f1_macro",  0) for m in models]
    acc_vals = [results[m].get("accuracy",  0) for m in models]

    x   = np.arange(len(models))
    w   = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))

    b1 = ax.bar(
        x - w/2, f1_vals,  w,
        label="F1 Macro", color="#1D9E75", alpha=0.85
    )
    b2 = ax.bar(
        x + w/2, acc_vals, w,
        label="Accuracy",  color="#3C7EC8", alpha=0.85
    )

    # Target line
    ax.axhline(
        0.9, color="red", linewidth=1.2,
        linestyle="--", alpha=0.6,
        label="Target F1 ≥ 0.90"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(
        models, rotation=20, ha="right", fontsize=10
    )
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title(
        "MINDSCAN — Model Comparison",
        fontsize=13, fontweight="bold"
    )
    ax.legend(fontsize=10)

    # Value labels
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.01, f"{h:.3f}",
                ha="center", va="bottom", fontsize=9
            )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Comparison plot saved: {save_path}")
    return save_path


# ── TEST ──────────────────────────────────────────

if __name__ == "__main__":
    # Quick test with dummy data
    y_true = [0, 1, 2, 3, 0, 1, 2, 3]
    y_pred = [0, 1, 2, 3, 0, 2, 2, 3]

    metrics = compute_metrics(y_true, y_pred)
    logger.info(f"Test metrics: {metrics}")
    print_report(y_true, y_pred, "Test Run")
    logger.info("evaluation.py OK!")