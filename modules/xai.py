# modules/xai.py

import os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import Dict, List, Tuple, Optional
from loguru import logger

import sys
sys.path.append("..")
from config import *


# ── 1. DSM-5 KEYWORDS PER DISORDER ───────────────

DSM5_KEYWORDS = {
    "Depression": [
        "hopeless", "worthless", "sad", "empty", "tearful",
        "guilty", "fatigue", "tired", "sleep", "insomnia",
        "appetite", "weight", "concentrate", "death",
        "suicidal", "anhedonia", "interest", "pleasure",
        "slow", "agitation", "crying", "meaningless"
    ],
    "Anxiety": [
        "worry", "anxious", "nervous", "panic", "fear",
        "tense", "restless", "irritable", "muscle", "tension",
        "sleep", "fatigue", "concentrate", "dread",
        "overwhelmed", "heart", "racing", "sweat", "phobia",
        "trembling", "breathless", "edge"
    ],
    "PTSD": [
        "flashback", "nightmare", "trauma", "avoidance",
        "triggered", "hypervigilant", "startle", "detached",
        "numb", "angry", "intrusive", "memory", "accident",
        "abuse", "assault", "violence", "reliving",
        "emotional", "jumpy", "isolated"
    ],
    "Normal": []
}


# ── 2. SHAP EXPLAINER ─────────────────────────────

class SHAPExplainer:

    def __init__(self, model_path: str = BIOBERT_SAVE_PATH):
        self.device    = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        mp = Path(model_path)
        # If given path doesn't exist, try resolving relative to project root
        if not mp.exists():
            project_root = Path(__file__).resolve().parents[1]
            candidate = project_root / model_path
            if candidate.exists():
                mp = candidate
            else:
                candidate2 = Path.cwd() / model_path
                if candidate2.exists():
                    mp = candidate2
        load_error = None
        if mp.exists() and mp.is_dir():
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(str(mp))
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    str(mp)
                )
                logger.info(f"SHAP Explainer loaded from local path {mp}")
            except Exception as e:
                load_error = e
                logger.warning("Failed loading SHAP model from %s: %s", mp, e)

        if (not mp.exists() or not mp.is_dir()) or load_error is not None:
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(model_path)
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    model_path
                )
                logger.info(f"SHAP Explainer loaded from identifier {model_path}")
            except Exception as e2:
                logger.warning("Failed loading SHAP model identifier %s: %s", model_path, e2)
                logger.info(f"Falling back to default model {MODEL_NAME} for SHAP Explainer")
                self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    MODEL_NAME
                )

        self.model.to(self.device)
        self.model.eval()
        logger.info("SHAP Explainer initialized.")

    def _predict_fn(self, texts: List[str]) -> np.ndarray:
        """Prediction function required by SHAP."""
        all_probs = []
        for text in texts:
            enc = self.tokenizer(
                text,
                return_tensors="pt",
                max_length=MAX_SEQ_LEN,
                truncation=True,
                padding="max_length"
            )
            with torch.no_grad():
                out   = self.model(
                    enc["input_ids"].to(self.device),
                    enc["attention_mask"].to(self.device)
                )
                probs = torch.softmax(
                    out.logits, dim=1
                ).cpu().numpy()[0]
            all_probs.append(probs)
        return np.array(all_probs)

    def explain(
        self,
        text:       str,
        pred_label: str,
        top_k:      int = TOP_K_SHAP
    ) -> Dict:
        """
        Compute SHAP values for predicted class.
        Returns word contributions + DSM-5 alignment.
        """
        try:
            import shap

            masker    = shap.maskers.Text(self.tokenizer)
            explainer = shap.Explainer(self._predict_fn, masker)
            shap_vals = explainer([text])

            label_idx = LABEL2ID.get(pred_label, 0)
            tokens    = shap_vals.data[0]
            values    = shap_vals.values[0][:, label_idx]

            word_shap = list(zip(tokens, values))
            sorted_ws = sorted(
                word_shap, key=lambda x: abs(x[1]), reverse=True
            )

            top_pos = [
                (w, float(v)) for w, v in sorted_ws if v > 0
            ][:top_k]
            top_neg = [
                (w, float(v)) for w, v in sorted_ws if v < 0
            ][:5]

            # DSM-5 alignment check
            dsm5_kws  = DSM5_KEYWORDS.get(pred_label, [])
            top_words = [w.lower().strip("##") for w, _ in top_pos]
            aligned   = [
                w for w in top_words
                if any(kw in w or w in kw for kw in dsm5_kws)
            ]
            align_score = len(aligned) / max(len(top_words), 1)

            return {
                "top_positive_words":    top_pos,
                "top_negative_words":    top_neg,
                "all_word_shap":         word_shap,
                "dsm5_aligned_words":    aligned,
                "dsm5_alignment_score":  round(align_score, 3),
                "method": "SHAP PartitionExplainer"
            }

        except Exception as e:
            logger.warning(f"SHAP failed: {e}. Using fallback.")
            return self._keyword_fallback(text, pred_label)

    def _keyword_fallback(
        self, text: str, pred_label: str
    ) -> Dict:
        """Keyword fallback when SHAP is unavailable."""
        dsm5_kws = DSM5_KEYWORDS.get(pred_label, [])
        tokens   = text.lower().split()
        found    = [
            (w, 1.0) for w in tokens if w in dsm5_kws
        ]
        return {
            "top_positive_words":   found[:TOP_K_SHAP],
            "top_negative_words":   [],
            "all_word_shap":        found,
            "dsm5_aligned_words":   [w for w, _ in found],
            "dsm5_alignment_score": round(
                len(found) / max(len(tokens), 1), 3
            ),
            "method": "Keyword fallback"
        }

    def plot_shap(
        self,
        word_shap:  List[Tuple[str, float]],
        pred_label: str,
        save_path:  str = "outputs/shap_plot.png"
    ) -> str:
        """Save SHAP bar chart as PNG."""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        top = sorted(
            word_shap, key=lambda x: abs(x[1]), reverse=True
        )[:15]
        top = top[::-1]   # bottom to top

        words  = [w for w, _ in top]
        values = [v for _, v in top]
        colors = [
            "#1D9E75" if v > 0 else "#D85A30" for v in values
        ]

        fig, ax = plt.subplots(figsize=(9, 5))
        bars    = ax.barh(
            words, values, color=colors,
            edgecolor="white", height=0.6
        )
        ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_xlabel(
            "SHAP value (contribution to prediction)",
            fontsize=11
        )
        ax.set_title(
            f"SHAP Word Contributions — {pred_label}",
            fontsize=13, fontweight="bold"
        )

        for bar, val in zip(bars, values):
            ax.text(
                val + (0.002 if val >= 0 else -0.002),
                bar.get_y() + bar.get_height() / 2,
                f"{val:+.3f}",
                va="center",
                ha="left" if val >= 0 else "right",
                fontsize=9
            )

        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"SHAP plot saved: {save_path}")
        return save_path


# ── 3. ATTENTION VISUALIZER ───────────────────────

class AttentionVisualizer:

    def __init__(self, model_path: str = BIOBERT_SAVE_PATH):
        self.device    = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        mp = Path(model_path)
        # If given path doesn't exist, try resolving relative to project root
        if not mp.exists():
            project_root = Path(__file__).resolve().parents[1]
            candidate = project_root / model_path
            if candidate.exists():
                mp = candidate
            else:
                candidate2 = Path.cwd() / model_path
                if candidate2.exists():
                    mp = candidate2
        load_error = None
        if mp.exists() and mp.is_dir():
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(str(mp))
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    str(mp), output_attentions=True
                )
                logger.info(f"AttentionVisualizer loaded from local path {mp}")
            except Exception as e:
                load_error = e
                logger.warning("Failed loading Attention model from %s: %s", mp, e)

        if (not mp.exists() or not mp.is_dir()) or load_error is not None:
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(model_path)
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    model_path, output_attentions=True
                )
                logger.info(f"AttentionVisualizer loaded from identifier {model_path}")
            except Exception as e2:
                logger.warning("Failed loading Attention model identifier %s: %s", model_path, e2)
                logger.info(f"Falling back to default model {MODEL_NAME} for AttentionVisualizer")
                self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    MODEL_NAME, output_attentions=True
                )

        self.model.to(self.device)
        self.model.eval()

    def get_attention(self, text: str) -> Dict:
        """
        Extract averaged attention weights from
        all 12 BioBERT encoder layers.
        """
        enc = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=MAX_SEQ_LEN,
            truncation=True
        )
        tokens = self.tokenizer.convert_ids_to_tokens(
            enc["input_ids"][0]
        )

        with torch.no_grad():
            out = self.model(
                enc["input_ids"].to(self.device),
                enc["attention_mask"].to(self.device)
            )

        # Average across all 12 layers and all heads
        attentions  = [
            a.squeeze(0).cpu().numpy() for a in out.attentions
        ]
        avg_attn    = np.mean(
            [a.mean(axis=0) for a in attentions], axis=0
        )
        cls_attn    = avg_attn[0, :]   # CLS → all tokens

        token_attn = list(zip(tokens, cls_attn.tolist()))

        # Filter special tokens
        filtered = [
            (t, a) for t, a in token_attn
            if t not in ["[CLS]", "[SEP]", "[PAD]"]
        ]
        top_attended = sorted(
            filtered, key=lambda x: x[1], reverse=True
        )[:10]

        return {
            "tokens":        tokens,
            "cls_attention": cls_attn.tolist(),
            "top_attended":  top_attended
        }

    def plot_attention_heatmap(
        self,
        text:      str,
        save_path: str = "outputs/attention_heatmap.png"
    ) -> str:
        """Save attention heatmap as PNG."""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        data    = self.get_attention(text)
        tokens  = data["tokens"][:20]
        values  = data["cls_attention"][:20]

        fig, ax = plt.subplots(figsize=(12, 2.5))
        matrix  = np.array(values).reshape(1, -1)
        im      = ax.imshow(
            matrix, cmap="Blues", aspect="auto", vmin=0
        )

        ax.set_xticks(range(len(tokens)))
        ax.set_xticklabels(
            tokens, rotation=45, ha="right", fontsize=9
        )
        ax.set_yticks([])
        ax.set_title(
            "[CLS] Attention Weights — Input Tokens",
            fontsize=12, fontweight="bold"
        )
        plt.colorbar(im, ax=ax, fraction=0.02, pad=0.04)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"Attention heatmap saved: {save_path}")
        return save_path


# ── 4. FAITHFULNESS TEST ──────────────────────────

def faithfulness_test(
    predictor,
    text:       str,
    shap_words: List[Tuple[str, float]],
    pred_label: str,
    top_k:      int = 5
) -> Dict:
    """
    Remove top-K SHAP words and check confidence drop.
    Significant drop → explanation is faithful.
    """
    orig    = predictor.predict(text)
    orig_c  = orig["all_probs"].get(pred_label, 0)

    # Remove top positive SHAP words
    top_words   = [
        w for w, v in sorted(
            shap_words, key=lambda x: x[1], reverse=True
        )[:top_k]
    ]
    masked_text = text
    for word in top_words:
        masked_text = masked_text.replace(word, "[MASK]")

    masked   = predictor.predict(masked_text)
    masked_c = masked["all_probs"].get(pred_label, 0)
    drop     = orig_c - masked_c

    return {
        "original_confidence": round(orig_c,  4),
        "masked_confidence":   round(masked_c, 4),
        "confidence_drop":     round(drop, 4),
        "words_removed":       top_words,
        "faithful":            drop > 0.05,
        "interpretation": (
            "SHAP is faithful to the model"
            if drop > 0.05
            else "Marginal faithfulness — review manually"
        )
    }


# ── TEST ──────────────────────────────────────────

if __name__ == "__main__":
    logger.info("xai.py loaded OK")
    logger.info(
        f"DSM-5 disorders: {list(DSM5_KEYWORDS.keys())}"
    )

    # Test keyword fallback
    explainer = SHAPExplainer.__new__(SHAPExplainer)
    result = explainer._keyword_fallback(
        text="I feel hopeless worthless and cannot sleep",
        pred_label="Depression"
    )
    logger.info(f"Fallback result: {result}")
    logger.info("xai.py OK!")