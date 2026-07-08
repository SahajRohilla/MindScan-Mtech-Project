# modules/severity.py

import os
import numpy as np
import joblib
from typing import Optional, Dict
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from loguru import logger

import sys
sys.path.append("..")
from config import *


# ── 1. PHQ-9 CLINICAL MAPPING ─────────────────────

def phq9_to_severity(score: float) -> str:
    """
    PHQ-9 clinically validated thresholds:
      0-4   → None
      5-9   → Mild
      10-14 → Moderate
      15+   → Severe
    """
    if score is None or np.isnan(float(score)):
        return "Unknown"
    score = float(score)
    if score < 5:    return "None"
    elif score <= 9:  return "Mild"
    elif score <= 14: return "Moderate"
    else:             return "Severe"


# ── 2. DSM-5 RULE-BASED KEYWORDS ─────────────────

DSM5_SEVERITY_KEYWORDS = {
    "Severe": [
        "suicidal", "suicide", "kill myself", "end my life",
        "self-harm", "cannot function", "completely hopeless",
        "psychotic", "hallucination", "cannot get out of bed",
        "stopped eating", "unbearable", "severe"
    ],
    "Moderate": [
        "most days", "significant difficulty", "cannot concentrate",
        "very low energy", "crying often", "feel worthless",
        "lost interest in everything", "sleep very badly",
        "moderate", "most of the time"
    ],
    "Mild": [
        "sometimes feel", "occasionally", "little low",
        "slight worry", "mild", "some days", "a bit anxious",
        "slightly", "minor difficulty", "a little"
    ]
}


def rule_based_severity(text: str, disorder: str) -> str:
    """
    DSM-5 keyword based severity fallback.
    Used when PHQ-9 score is not available.
    """
    if disorder == "Normal":
        return "None"

    text_lower = text.lower()
    scores = {"Severe": 0, "Moderate": 0, "Mild": 0}

    for level, keywords in DSM5_SEVERITY_KEYWORDS.items():
        for kw in keywords:
            if kw in text_lower:
                scores[level] += 1

    if max(scores.values()) == 0:
        return "Unknown"

    return max(scores, key=scores.get)


# ── 3. SEVERITY ESTIMATOR ─────────────────────────

class SeverityEstimator:
    """
    3-stage severity estimation:

    Stage 1 → PHQ-9 score (clinical ground truth)
    Stage 2 → ML classifier on BioBERT embedding
    Stage 3 → DSM-5 rule-based fallback
    """

    def __init__(self, model_path: str = SEVERITY_SAVE_PATH):
        self.model_path = model_path
        self.clf        = None
        self.le         = LabelEncoder()
        self._load()

    def _load(self):
        clf_path = os.path.join(self.model_path, "severity_clf.pkl")
        le_path  = os.path.join(self.model_path, "label_enc.pkl")

        if os.path.exists(clf_path) and os.path.exists(le_path):
            self.clf = joblib.load(clf_path)
            self.le  = joblib.load(le_path)
            logger.info("Severity classifier loaded.")
        else:
            logger.warning(
                "Severity model not found. "
                "Rule-based fallback will be used."
            )

    def train(
        self,
        X: np.ndarray,
        y_severity: list
    ):
        """
        Train severity classifier on BioBERT embeddings.
        X → CLS embeddings (n_samples x 768)
        y_severity → list of severity label strings
        """
        os.makedirs(self.model_path, exist_ok=True)

        y_enc    = self.le.fit_transform(y_severity)
        self.clf = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=SEED
        )
        self.clf.fit(X, y_enc)

        joblib.dump(
            self.clf,
            os.path.join(self.model_path, "severity_clf.pkl")
        )
        joblib.dump(
            self.le,
            os.path.join(self.model_path, "label_enc.pkl")
        )
        logger.info("Severity classifier trained and saved.")

    def estimate(
        self,
        text:      str,
        disorder:  str,
        phq_score: Optional[float]    = None,
        embedding: Optional[np.ndarray] = None
    ) -> Dict:
        """
        Main severity estimation method.

        Returns:
            severity   → Mild / Moderate / Severe / None / Uncertain
            method     → which stage was used
            confidence → float or None
        """

        # ── Stage 1: PHQ-9 score ──────────────────
        if phq_score is not None:
            severity = phq9_to_severity(phq_score)
            return {
                "severity":   severity,
                "method":     "PHQ-9 clinical scoring",
                "confidence": 1.0
            }

        # ── Stage 2: ML classifier ────────────────
        if self.clf is not None and embedding is not None:
            proba    = self.clf.predict_proba(
                embedding.reshape(1, -1)
            )[0]
            pred_idx = int(np.argmax(proba))
            severity = self.le.inverse_transform([pred_idx])[0]
            conf     = float(proba[pred_idx])

            if conf < UNCERTAINTY_THRESH:
                severity = "Uncertain"

            return {
                "severity":   severity,
                "method":     "ML classifier",
                "confidence": round(conf, 4)
            }

        # ── Stage 3: DSM-5 rule-based ─────────────
        severity = rule_based_severity(text, disorder)
        return {
            "severity":   severity,
            "method":     "DSM-5 rule-based",
            "confidence": None
        }


# ── TEST ──────────────────────────────────────────

if __name__ == "__main__":
    est = SeverityEstimator()

    # Test Stage 1 — PHQ-9
    r1 = est.estimate(
        text="I feel hopeless all the time.",
        disorder="Depression",
        phq_score=17
    )
    logger.info(f"Stage 1 (PHQ-9):     {r1}")

    # Test Stage 3 — Rule-based
    r2 = est.estimate(
        text="I feel a bit low and occasionally anxious.",
        disorder="Anxiety"
    )
    logger.info(f"Stage 3 (Rule-based): {r2}")

    # Test Normal
    r3 = est.estimate(
        text="Everything is going well in my life.",
        disorder="Normal"
    )
    logger.info(f"Normal case:          {r3}")

    logger.info("severity.py OK!")