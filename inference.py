# inference.py

import os
import json
from loguru import logger

from config import *
from modules.model    import MindScanPredictor
from modules.severity import SeverityEstimator
from modules.xai      import (
    SHAPExplainer,
    AttentionVisualizer,
    faithfulness_test
)


# ── SAMPLE TEXTS FOR DEMO ─────────────────────────

DEMO_TEXTS = {
    "Depression": (
        "I have been feeling completely hopeless for weeks. "
        "I lost interest in everything I used to enjoy. "
        "Sleep is impossible and I feel worthless every day. "
        "Nothing seems meaningful anymore and I cry constantly."
    ),
    "Anxiety": (
        "I cannot stop worrying about everything. "
        "My heart races even when nothing is wrong. "
        "I feel tense and on edge all the time. "
        "Panic attacks are happening almost every day now."
    ),
    "PTSD": (
        "I keep having flashbacks to the accident. "
        "Nightmares wake me up every night. "
        "I avoid anything that reminds me of the trauma. "
        "I feel detached from everyone around me."
    ),
    "Normal": (
        "Things have been going really well lately. "
        "I feel happy and motivated at work. "
        "My relationships are strong and I sleep well. "
        "I feel positive about the future."
    )
}


def run_inference():
    logger.info("=" * 55)
    logger.info("   MINDSCAN — Inference Demo")
    logger.info("=" * 55)

    # ── Load models ───────────────────────────────
    logger.info("\nLoading models...")

    predictor    = MindScanPredictor(BIOBERT_SAVE_PATH)
    severity_est = SeverityEstimator(SEVERITY_SAVE_PATH)
    explainer    = SHAPExplainer(BIOBERT_SAVE_PATH)
    attn_viz     = AttentionVisualizer(BIOBERT_SAVE_PATH)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_results = []

    for true_label, text in DEMO_TEXTS.items():
        logger.info("\n" + "─" * 55)
        logger.info(f"True Label : {true_label}")
        logger.info(f"Text       : {text[:60]}...")

        # ── 1. Predict disorder ───────────────────
        pred = predictor.predict(text)

        logger.info(f"Predicted  : {pred['label']}")
        logger.info(f"Confidence : {pred['confidence']:.1%}")
        logger.info(f"Uncertain  : {pred['uncertain']}")
        logger.info(
            "All probs  : " +
            " | ".join([
                f"{k}: {v:.3f}"
                for k, v in pred["all_probs"].items()
            ])
        )

        # ── 2. Severity estimation ─────────────────
        sev = severity_est.estimate(
            text=text,
            disorder=pred["label_raw"]
        )
        logger.info(
            f"Severity   : {sev['severity']} "
            f"({sev['method']})"
        )

        # ── 3. SHAP explanation ───────────────────
        logger.info("Computing SHAP...")
        xai = explainer.explain(
            text=text,
            pred_label=pred["label_raw"]
        )

        logger.info(
            "Top positive words: " +
            str([w for w, _ in xai["top_positive_words"][:5]])
        )
        logger.info(
            "DSM-5 aligned    : " +
            str(xai["dsm5_aligned_words"][:5])
        )
        logger.info(
            f"DSM-5 score      : "
            f"{xai['dsm5_alignment_score']:.0%}"
        )

        # ── 4. Save SHAP plot ─────────────────────
        shap_path = os.path.join(
            OUTPUT_DIR,
            f"shap_{true_label.lower()}.png"
        )
        explainer.plot_shap(
            word_shap=xai["all_word_shap"],
            pred_label=pred["label_raw"],
            save_path=shap_path
        )

        # ── 5. Attention heatmap ──────────────────
        attn_path = os.path.join(
            OUTPUT_DIR,
            f"attention_{true_label.lower()}.png"
        )
        attn_viz.plot_attention_heatmap(
            text=text,
            save_path=attn_path
        )

        # ── 6. Faithfulness test ──────────────────
        faith = faithfulness_test(
            predictor=predictor,
            text=text,
            shap_words=xai["all_word_shap"],
            pred_label=pred["label_raw"],
            top_k=5
        )
        logger.info(
            f"Faithfulness     : "
            f"{faith['interpretation']}"
        )
        logger.info(
            f"Confidence drop  : "
            f"{faith['confidence_drop']:.4f}"
        )

        # ── 7. Clinical summary ───────────────────
        summary = _make_summary(pred, sev, xai)
        logger.info(f"Summary    : {summary}")

        # Collect result
        all_results.append({
            "true_label":    true_label,
            "predicted":     pred["label"],
            "confidence":    pred["confidence"],
            "uncertain":     pred["uncertain"],
            "all_probs":     pred["all_probs"],
            "severity":      sev["severity"],
            "sev_method":    sev["method"],
            "top_pos_words": [
                w for w, _ in
                xai["top_positive_words"][:5]
            ],
            "dsm5_aligned":  xai["dsm5_aligned_words"][:5],
            "dsm5_score":    xai["dsm5_alignment_score"],
            "faithful":      faith["faithful"],
            "conf_drop":     faith["confidence_drop"],
            "summary":       summary
        })

    # ── Save all results ──────────────────────────
    out_path = os.path.join(
        OUTPUT_DIR, "inference_results.json"
    )
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)

    logger.info("\n" + "=" * 55)
    logger.info("   Inference Demo Complete!")
    logger.info(f"   Results → {out_path}")
    logger.info(f"   Plots   → {OUTPUT_DIR}")
    logger.info("=" * 55)

    # ── Print summary table ───────────────────────
    _print_summary_table(all_results)

    return all_results


# ── SINGLE TEXT PREDICTION ────────────────────────

def predict_single(
    text:      str,
    phq_score: float = None,
    explain:   bool  = True
) -> dict:
    """
    Quick prediction for a single text.
    Use this for testing individual inputs.
    """
    predictor    = MindScanPredictor(BIOBERT_SAVE_PATH)
    severity_est = SeverityEstimator(SEVERITY_SAVE_PATH)

    pred = predictor.predict(text)
    sev  = severity_est.estimate(
        text=text,
        disorder=pred["label_raw"],
        phq_score=phq_score
    )

    result = {
        "disorder":   pred["label"],
        "confidence": pred["confidence"],
        "uncertain":  pred["uncertain"],
        "all_probs":  pred["all_probs"],
        "severity":   sev["severity"],
        "sev_method": sev["method"],
    }

    if explain:
        explainer = SHAPExplainer(BIOBERT_SAVE_PATH)
        xai = explainer.explain(
            text=text,
            pred_label=pred["label_raw"]
        )
        result["top_words"]   = [
            w for w, _ in xai["top_positive_words"][:5]
        ]
        result["dsm5_aligned"] = xai["dsm5_aligned_words"]
        result["dsm5_score"]   = xai["dsm5_alignment_score"]
        result["summary"]      = _make_summary(pred, sev, xai)

    return result


# ── HELPERS ───────────────────────────────────────

def _make_summary(
    pred: dict,
    sev:  dict,
    xai:  dict
) -> str:
    disorder = pred["label"]
    conf     = pred["confidence"]
    severity = sev["severity"]
    aligned  = xai.get("dsm5_aligned_words", [])
    note     = (
        " (LOW CONFIDENCE)" if pred["uncertain"] else ""
    )

    if disorder == "Normal":
        return (
            f"No disorder detected{note}. "
            f"Confidence: {conf:.1%}. "
            f"Routine follow-up advised."
        )

    kw = ", ".join(aligned[:5]) if aligned else "See SHAP"
    return (
        f"{disorder} detected{note}. "
        f"Confidence: {conf:.1%}. "
        f"Severity: {severity}. "
        f"Key indicators: {kw}. "
        f"DSM-5 alignment: "
        f"{xai.get('dsm5_alignment_score', 0):.0%}."
    )


def _print_summary_table(results: list):
    logger.info("\n" + "=" * 55)
    logger.info("SUMMARY TABLE")
    logger.info("=" * 55)
    logger.info(
        f"{'True':<12} {'Predicted':<12} "
        f"{'Conf':>6} {'Severity':<10} {'Faithful'}"
    )
    logger.info("─" * 55)
    for r in results:
        match = "✓" if r["true_label"] == r["predicted"] else "✗"
        logger.info(
            f"{r['true_label']:<12} "
            f"{r['predicted']:<12} "
            f"{r['confidence']:>6.1%} "
            f"{r['severity']:<10} "
            f"{'Yes' if r['faithful'] else 'No'} {match}"
        )
    logger.info("=" * 55)


# ── RUN ───────────────────────────────────────────

if __name__ == "__main__":
    run_inference()