# modules/model.py

import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup
)
from torch.optim import AdamW
from sklearn.utils.class_weight import compute_class_weight
from loguru import logger
from tqdm import tqdm
from typing import Dict, List, Tuple

import sys
from pathlib import Path
sys.path.append("..")
from config import *


# ── 1. MODEL ──────────────────────────────────────

class MindScanClassifier(nn.Module):
    """
    BioBERT + classification head
    BioBERT → [CLS] → Dropout(0.1) → Linear → 4 classes
    """

    def __init__(self, model_name: str = MODEL_NAME,
                 num_labels: int = NUM_LABELS):
        super().__init__()
        self.biobert = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            hidden_dropout_prob=DROPOUT,
            attention_probs_dropout_prob=DROPOUT,
            id2label=ID2LABEL,
            label2id=LABEL2ID,
        )

    def forward(self, input_ids, attention_mask, labels=None):
        return self.biobert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )


# ── 2. TRAINER ────────────────────────────────────

class MindScanTrainer:

    def __init__(self, model: MindScanClassifier,
                 train_labels: List[int]):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        logger.info(f"Device: {self.device}")

        self.model = model.to(self.device)

        # Class weights for imbalanced data
        classes = np.array(sorted(set(train_labels)))
        weights = compute_class_weight(
            class_weight="balanced",
            classes=classes,
            y=np.array(train_labels)
        )
        self.class_weights = torch.tensor(
            weights, dtype=torch.float
        ).to(self.device)

        logger.info(
            f"Class weights: "
            f"{dict(zip(LABEL_NAMES, weights.round(3)))}"
        )

    def train(
        self,
        train_loader: DataLoader,
        val_loader:   DataLoader,
        save_path:    str = BIOBERT_SAVE_PATH
    ) -> Dict:

        os.makedirs(save_path, exist_ok=True)

        optimizer = AdamW(
            self.model.parameters(),
            lr=LR,
            weight_decay=WEIGHT_DECAY
        )

        total_steps  = len(train_loader) * EPOCHS
        warmup_steps = int(total_steps * WARMUP_RATIO)

        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )

        loss_fn = nn.CrossEntropyLoss(weight=self.class_weights)

        history = {
            "train_loss": [],
            "val_loss":   [],
            "val_f1":     []
        }

        best_val_loss  = float("inf")
        patience_count = 0

        for epoch in range(1, EPOCHS + 1):

            # ── Train ──
            self.model.train()
            train_loss = 0.0
            pbar = tqdm(
                train_loader,
                desc=f"Epoch {epoch}/{EPOCHS} [Train]"
            )

            for batch in pbar:
                input_ids  = batch["input_ids"].to(self.device)
                attn_mask  = batch["attention_mask"].to(self.device)
                labels     = batch["labels"].to(self.device)

                optimizer.zero_grad()
                outputs = self.model(input_ids, attn_mask)
                loss    = loss_fn(outputs.logits, labels)
                loss.backward()

                nn.utils.clip_grad_norm_(
                    self.model.parameters(), max_norm=1.0
                )
                optimizer.step()
                scheduler.step()

                train_loss += loss.item()
                pbar.set_postfix({"loss": f"{loss.item():.4f}"})

            avg_train = train_loss / len(train_loader)

            # ── Validate ──
            val_loss, val_f1 = self._evaluate(val_loader, loss_fn)

            history["train_loss"].append(avg_train)
            history["val_loss"].append(val_loss)
            history["val_f1"].append(val_f1)

            logger.info(
                f"Epoch {epoch} | "
                f"Train: {avg_train:.4f} | "
                f"Val: {val_loss:.4f} | "
                f"F1: {val_f1:.4f}"
            )

            # ── Early Stopping ──
            if val_loss < best_val_loss:
                best_val_loss  = val_loss
                patience_count = 0
                self.model.biobert.save_pretrained(save_path)
                AutoTokenizer.from_pretrained(
                    MODEL_NAME
                ).save_pretrained(save_path)
                logger.info(f"  ✓ Best model saved → {save_path}")
            else:
                patience_count += 1
                logger.info(
                    f"  No improvement "
                    f"({patience_count}/{PATIENCE})"
                )
                if patience_count >= PATIENCE:
                    logger.info("Early stopping triggered.")
                    break

        return history

    def _evaluate(
        self,
        loader:  DataLoader,
        loss_fn: nn.Module
    ) -> Tuple[float, float]:

        from sklearn.metrics import f1_score

        self.model.eval()
        total_loss = 0.0
        all_preds, all_labels = [], []

        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(self.device)
                attn_mask = batch["attention_mask"].to(self.device)
                labels    = batch["labels"].to(self.device)

                outputs = self.model(input_ids, attn_mask)
                loss    = loss_fn(outputs.logits, labels)
                total_loss += loss.item()

                preds = torch.argmax(outputs.logits, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        avg_loss = total_loss / len(loader)
        macro_f1 = f1_score(
            all_labels, all_preds,
            average="macro", zero_division=0
        )
        return avg_loss, macro_f1


# ── 3. PREDICTOR ──────────────────────────────────

class MindScanPredictor:

    def __init__(self, model_path: str = BIOBERT_SAVE_PATH):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        # Try loading from a local directory first; if not present,
        # try treating model_path as a Hugging Face model identifier.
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
                logger.info(f"Predictor loaded from local path {mp}")
            except Exception as e:
                load_error = e
                logger.warning(
                    "Failed loading from local path %s: %s",
                    mp, e
                )

        if (not mp.exists() or not mp.is_dir()) or load_error is not None:
            try:
                # Try loading as a Hugging Face model identifier
                self.tokenizer = AutoTokenizer.from_pretrained(model_path)
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    model_path
                )
                logger.info(f"Predictor loaded from identifier {model_path}")
            except Exception as e2:
                logger.warning(
                    "Failed loading model identifier %s: %s",
                    model_path, e2
                )
                # Fallback to the default MODEL_NAME
                logger.info(f"Falling back to default model {MODEL_NAME}")
                self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    MODEL_NAME
                )

        self.model.to(self.device)
        self.model.eval()
        # Load optional calibration (temperature) if present
        self.temperature = 1.0
        try:
            import json
            calib_path = Path(model_path) / "calibration.json"
            if not calib_path.exists():
                # try models/ dir
                calib_path = Path("models") / "calibration.json"
            if calib_path.exists():
                with open(calib_path, "r", encoding="utf-8") as fh:
                    calib = json.load(fh)
                    t = float(calib.get("temperature", 1.0))
                    if t > 0:
                        self.temperature = t
                        logger.info(f"Loaded temperature scaling T={t}")
        except Exception:
            pass

    def predict(self, text: str) -> Dict:

        from modules.preprocessing import (
            MindScanTokenizer, clean_text
        )
        tok  = MindScanTokenizer()
        text = clean_text(text)

        # Check token length
        test_enc = self.tokenizer(
            text, return_tensors="pt",
            add_special_tokens=False
        )
        n_tokens = test_enc["input_ids"].shape[1]

        if n_tokens <= MAX_SEQ_LEN - 2:
            probs = self._predict_single(text, tok)
        else:
            probs = self._predict_sliding_window(text, tok)

        # Apply temperature scaling if available (approximate from probs)
        try:
            if hasattr(self, "temperature") and self.temperature != 1.0:
                eps = 1e-12
                logits = np.log(np.clip(probs, eps, 1.0))
                scaled = np.exp(logits / float(self.temperature))
                probs = scaled / np.sum(scaled)
        except Exception:
            pass

        pred_id    = int(np.argmax(probs))
        confidence = float(probs[pred_id])
        label      = ID2LABEL[pred_id]
        uncertain  = confidence < UNCERTAINTY_THRESH

        return {
            "label":      "Uncertain" if uncertain else label,
            "label_raw":  label,
            "confidence": round(confidence, 4),
            "uncertain":  uncertain,
            "all_probs":  {
                LABEL_NAMES[i]: round(float(p), 4)
                for i, p in enumerate(probs)
            }
        }

    def _predict_single(self, text: str, tok) -> np.ndarray:
        enc = tok.tokenize_single(text)
        with torch.no_grad():
            out = self.model(
                input_ids=enc["input_ids"].to(self.device),
                attention_mask=enc["attention_mask"].to(self.device)
            )
        return torch.softmax(
            out.logits, dim=1
        ).cpu().numpy()[0]

    def _predict_sliding_window(
        self, text: str, tok
    ) -> np.ndarray:
        chunks    = tok.tokenize_with_sliding_window(text)
        all_probs = []

        for chunk in chunks:
            ids  = torch.tensor([chunk["input_ids"]]).to(self.device)
            mask = torch.tensor(
                [chunk["attention_mask"]]
            ).to(self.device)

            with torch.no_grad():
                out = self.model(
                    input_ids=ids, attention_mask=mask
                )
            probs = torch.softmax(
                out.logits, dim=1
            ).cpu().numpy()[0]
            all_probs.append(probs)

        # Average probabilities across all chunks
        return np.mean(all_probs, axis=0)


# ── TEST ──────────────────────────────────────────

if __name__ == "__main__":
    logger.info("model.py loaded OK")
    logger.info(f"Labels: {LABEL_NAMES}")
    logger.info(f"Model : {MODEL_NAME}")