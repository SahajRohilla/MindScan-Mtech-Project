# api/main.py

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, Dict, List
from loguru import logger
import os, sys
sys.path.append("..")
from config import *

app = FastAPI(
    title="MINDSCAN API",
    description=(
        "Mental Health Disorder Detection and "
        "Severity Classification from Clinical Text "
        "Using Explainable BioBERT"
    ),
    version="1.0.0"
)

# ── CORS ──────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── LAZY MODEL LOADING ────────────────────────────
predictor      = None
severity_est   = None
shap_explainer = None
attn_viz       = None


def load_models():
    global predictor, severity_est, shap_explainer, attn_viz

    if predictor is not None:
        return   # already loaded

    try:
        from modules.model    import MindScanPredictor
        from modules.severity import SeverityEstimator
        from modules.xai      import (
            SHAPExplainer, AttentionVisualizer
        )

        predictor      = MindScanPredictor(BIOBERT_SAVE_PATH)
        severity_est   = SeverityEstimator(SEVERITY_SAVE_PATH)
        shap_explainer = SHAPExplainer(BIOBERT_SAVE_PATH)
        attn_viz       = AttentionVisualizer(BIOBERT_SAVE_PATH)
        logger.info("All models loaded.")

    except Exception as e:
        logger.error(f"Model loading failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Model loading failed: {str(e)}"
        )


# ── SCHEMAS ───────────────────────────────────────

class PredictRequest(BaseModel):
    text:      str           = Field(
        ..., min_length=10,
        description="Clinical text to analyze"
    )
    phq_score: Optional[float] = Field(
        None, ge=0, le=27,
        description="PHQ-9 score if available"
    )
    explain:   bool          = Field(
        True,
        description="Include SHAP explanation"
    )


class WordScore(BaseModel):
    word:  str
    score: float


class SeverityOut(BaseModel):
    severity:   str
    method:     str
    confidence: Optional[float]


class PredictResponse(BaseModel):
    disorder:             str
    confidence:           float
    uncertain:            bool
    all_probabilities:    Dict[str, float]
    severity:             SeverityOut
    top_positive_words:   List[WordScore]
    top_negative_words:   List[WordScore]
    dsm5_aligned_words:   List[str]
    dsm5_alignment_score: float
    shap_method:          str
    clinical_summary:     str


# ── ENDPOINTS ─────────────────────────────────────

@app.get("/", tags=["Info"])
def root():
    return {
        "name":    "MINDSCAN API",
        "version": "1.0.0",
        "status":  "running"
    }


@app.get("/health", tags=["Info"])
def health():
    try:
        # Attempt to ensure models are loaded for a truthful health check
        if predictor is None:
            load_models()
        return {
            "status": "OK",
            "models_loaded": True
        }
    except Exception as e:
        logger.warning(f"Health check: models not loaded: {e}")
        return {
            "status": "OK",
            "models_loaded": False,
            "error": str(e)
        }


@app.get("/labels", tags=["Info"])
def get_labels():
    return {
        "disorder_labels": LABEL_NAMES,
        "severity_labels": SEVERITY_LABELS,
        "model":           MODEL_NAME
    }


@app.post(
    "/predict",
    response_model=PredictResponse,
    tags=["Prediction"]
)
def predict(req: PredictRequest):
    """
    Main prediction endpoint.
    Returns disorder, severity, SHAP, clinical summary.
    """
    load_models()

    # 1. Disorder classification
    pred = predictor.predict(req.text)

    # 2. Severity estimation
    sev = severity_est.estimate(
        text=req.text,
        disorder=pred["label_raw"],
        phq_score=req.phq_score
    )

    # 3. XAI — SHAP
    # Only compute SHAP explanations if client asked for it AND
    # model is sufficiently confident. Otherwise return empty SHAP.
    allow_explain = req.explain and (not pred["uncertain"])
    if allow_explain:
        xai = shap_explainer.explain(
            req.text, pred["label_raw"]
        )
    else:
        xai = {
            "top_positive_words":   [],
            "top_negative_words":   [],
            "dsm5_aligned_words":   [],
            "dsm5_alignment_score": 0.0,
            "method":               "disabled",
            "explain_allowed":      allow_explain
        }

    # 4. Clinical summary
    summary = _clinical_summary(pred, sev, xai)

    return PredictResponse(
        disorder           = pred["label"],
        confidence         = pred["confidence"],
        uncertain          = pred["uncertain"],
        all_probabilities  = pred["all_probs"],
        severity           = SeverityOut(**sev),
        top_positive_words = [
            WordScore(word=w, score=round(s, 4))
            for w, s in xai["top_positive_words"]
        ],
        top_negative_words = [
            WordScore(word=w, score=round(s, 4))
            for w, s in xai["top_negative_words"]
        ],
        dsm5_aligned_words   = xai["dsm5_aligned_words"],
        dsm5_alignment_score = xai["dsm5_alignment_score"],
        shap_method          = xai["method"],
        clinical_summary     = summary
    )


@app.post("/attention", tags=["XAI"])
def get_attention(req: PredictRequest):
    """Attention weights for visualization."""
    load_models()
    att = attn_viz.get_attention(req.text)
    return {
        "tokens":        att["tokens"],
        "cls_attention": att["cls_attention"],
        "top_attended":  att["top_attended"]
    }


@app.post("/batch_predict", tags=["Prediction"])
def batch_predict(texts: List[str]):
    """Batch prediction — max 20 texts."""
    load_models()
    results = []

    for text in texts[:20]:
        try:
            pred = predictor.predict(text)
            sev  = severity_est.estimate(
                text=text,
                disorder=pred["label_raw"]
            )
            results.append({
                "preview":    text[:80] + "...",
                "disorder":   pred["label"],
                "confidence": pred["confidence"],
                "severity":   sev["severity"]
            })
        except Exception as e:
            results.append({"error": str(e)})

    return {
        "results": results,
        "count":   len(results)
    }


# ── CLINICAL SUMMARY ──────────────────────────────

def _clinical_summary(
    pred: Dict,
    sev:  Dict,
    xai:  Dict
) -> str:

    disorder  = pred["label"]
    conf      = pred["confidence"]
    severity  = sev["severity"]
    aligned   = xai.get("dsm5_aligned_words", [])
    note      = (
        " (LOW CONFIDENCE — manual review advised)"
        if pred["uncertain"] else ""
    )

    if disorder == "Normal":
        return (
            f"MINDSCAN: No significant mental health disorder "
            f"indicators detected{note}. "
            f"Confidence: {conf:.1%}. "
            f"Routine follow-up advised."
        )

    kw_str = ", ".join(aligned[:5]) if aligned else "See SHAP"
    return (
        f"MINDSCAN: {disorder} detected — "
        f"Confidence: {conf:.1%}{note}. "
        f"Severity: {severity} ({sev['method']}). "
        f"Key indicators: {kw_str}. "
        f"DSM-5 alignment: "
        f"{xai.get('dsm5_alignment_score', 0):.0%}. "
        f"This report supports — not replaces — "
        f"clinical judgment."
    )


# ── RUN ───────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=API_HOST,
        port=API_PORT,
        reload=True
    )