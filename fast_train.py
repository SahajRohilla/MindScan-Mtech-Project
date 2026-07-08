# fast_train.py
# CPU-optimised fine-tuning for MindScan
# Strategy:
#   - Use 500 samples per class (2 000 total) → much faster
#   - Batch size 8, 3 epochs, early stopping patience 1
#   - max_len=128 (shorter sequences)
#   - Starts from mental-bert-base-uncased
#   - Expected time on CPU: ~20-30 minutes

import os, json, torch, numpy as np
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from torch.optim import AdamW
from sklearn.metrics import f1_score, classification_report
from loguru import logger
from tqdm import tqdm

from config import *
from modules.preprocessing import build_dataset, split_dataset, clean_text

# ── Fast-train hyper-params ───────────────────────
FAST_SAMPLES_PER_CLASS = 500
FAST_BATCH             = 8
FAST_EPOCHS            = 3
FAST_LR                = 3e-5
FAST_PATIENCE          = 1
FAST_MAX_LEN           = 128
FAST_SAVE_PATH         = BIOBERT_SAVE_PATH


# ── Minimal Dataset ───────────────────────────────
class FastDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=FAST_MAX_LEN):
        self.encodings = tokenizer(
            texts,
            max_length=max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids":      self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels":         self.labels[idx],
        }


# ── Helpers ───────────────────────────────────────
def balance_sample(df, n_per_class=FAST_SAMPLES_PER_CLASS, seed=42):
    import pandas as pd
    parts = []
    for lbl in LABEL_NAMES:
        sub = df[df["label"] == lbl]
        if len(sub) == 0:
            logger.warning(f"No samples for {lbl}!")
            continue
        n = min(n_per_class, len(sub))
        parts.append(sub.sample(n, random_state=seed))
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def evaluate(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0
    loss_fn = torch.nn.CrossEntropyLoss()
    with torch.no_grad():
        for batch in loader:
            ids  = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labs = batch["labels"].to(device)
            out  = model(input_ids=ids, attention_mask=mask)
            loss = loss_fn(out.logits, labs)
            total_loss += loss.item()
            preds = torch.argmax(out.logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labs.cpu().numpy())
    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return total_loss / len(loader), f1, all_preds, all_labels


def main():
    logger.info("=" * 55)
    logger.info("  MINDSCAN — Fast CPU Training")
    logger.info(f"  {FAST_SAMPLES_PER_CLASS} samples/class | "
                f"batch={FAST_BATCH} | epochs={FAST_EPOCHS} | "
                f"maxlen={FAST_MAX_LEN}")
    logger.info("=" * 55)

    device = torch.device("cpu")

    # ── 1. Load & balance data ────────────────────
    logger.info("\n[1/5] Loading data...")
    df = build_dataset()
    train_df, val_df, test_df = split_dataset(df)

    train_df = balance_sample(train_df, FAST_SAMPLES_PER_CLASS)
    val_df   = balance_sample(val_df,   max(50, FAST_SAMPLES_PER_CLASS // 5))
    test_df  = balance_sample(test_df,  max(50, FAST_SAMPLES_PER_CLASS // 5))

    logger.info(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
    logger.info(f"Train label dist:\n{train_df['label'].value_counts()}")

    # ── 2. Tokenise ───────────────────────────────
    logger.info("\n[2/5] Tokenising (max_len=128)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    train_texts = [clean_text(t) for t in train_df["text"].tolist()]
    val_texts   = [clean_text(t) for t in val_df["text"].tolist()]
    test_texts  = [clean_text(t) for t in test_df["text"].tolist()]

    train_ds = FastDataset(train_texts, train_df["label_id"].tolist(), tokenizer)
    val_ds   = FastDataset(val_texts,   val_df["label_id"].tolist(),   tokenizer)
    test_ds  = FastDataset(test_texts,  test_df["label_id"].tolist(),  tokenizer)

    train_loader = DataLoader(train_ds, batch_size=FAST_BATCH, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=FAST_BATCH * 2)
    test_loader  = DataLoader(test_ds,  batch_size=FAST_BATCH * 2)
    logger.info(f"Train batches: {len(train_loader)} "
                f"(~{len(train_loader)*1.5/60:.0f}-{len(train_loader)*2.5/60:.0f} min/epoch on CPU)")

    # ── 3. Load model ─────────────────────────────
    logger.info("\n[3/5] Loading model from mental-bert-base-uncased...")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
        ignore_mismatched_sizes=True,
    )
    model.to(device)
    logger.info(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ── 4. Train ──────────────────────────────────
    logger.info("\n[4/5] Training...")
    optimizer   = AdamW(model.parameters(), lr=FAST_LR, weight_decay=0.01)
    total_steps = len(train_loader) * FAST_EPOCHS
    scheduler   = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, total_steps // 10),
        num_training_steps=total_steps,
    )
    loss_fn = torch.nn.CrossEntropyLoss()

    best_f1      = 0.0
    patience_cnt = 0
    history      = {"train_loss": [], "val_loss": [], "val_f1": []}

    for epoch in range(1, FAST_EPOCHS + 1):
        model.train()
        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{FAST_EPOCHS}")
        for batch in pbar:
            ids  = batch["input_ids"].to(device)
            mask = batch["attention_mask"].to(device)
            labs = batch["labels"].to(device)

            optimizer.zero_grad()
            out  = model(input_ids=ids, attention_mask=mask)
            loss = loss_fn(out.logits, labs)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            train_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_train = train_loss / len(train_loader)
        val_loss, val_f1, _, _ = evaluate(model, val_loader, device)

        history["train_loss"].append(avg_train)
        history["val_loss"].append(val_loss)
        history["val_f1"].append(val_f1)

        logger.info(
            f"Epoch {epoch} | Train: {avg_train:.4f} | "
            f"Val: {val_loss:.4f} | Val F1: {val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            patience_cnt = 0
            os.makedirs(FAST_SAVE_PATH, exist_ok=True)
            model.save_pretrained(FAST_SAVE_PATH)
            tokenizer.save_pretrained(FAST_SAVE_PATH)
            logger.info(f"  ✓ Best model saved → {FAST_SAVE_PATH}  (F1={best_f1:.4f})")
        else:
            patience_cnt += 1
            logger.info(f"  No improvement ({patience_cnt}/{FAST_PATIENCE})")
            if patience_cnt >= FAST_PATIENCE:
                logger.info("Early stopping.")
                break

    # ── 5. Test evaluation ────────────────────────
    logger.info("\n[5/5] Evaluating best model on test set...")
    model = AutoModelForSequenceClassification.from_pretrained(FAST_SAVE_PATH)
    model.to(device)

    _, test_f1, test_preds, test_labels = evaluate(model, test_loader, device)
    report = classification_report(
        test_labels, test_preds,
        target_names=LABEL_NAMES, zero_division=0
    )
    logger.info(f"\nTest F1 (macro): {test_f1:.4f}")
    logger.info(f"\nClassification Report:\n{report}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)
    with open(os.path.join(OUTPUT_DIR, "fast_train_results.json"), "w") as f:
        json.dump({"best_val_f1": round(best_f1, 4),
                   "test_f1": round(test_f1, 4),
                   "report": report}, f, indent=2)

    # ── Quick sanity check ────────────────────────
    logger.info("\n── Sanity Check ──────────────────────────────")
    from modules.model import MindScanPredictor
    predictor = MindScanPredictor(FAST_SAVE_PATH)
    checks = [
        ("I feel hopeless every day",                          "Depression"),
        ("I cannot stop worrying, my heart races constantly",  "Anxiety"),
        ("Flashbacks and nightmares keep me awake every night","PTSD"),
        ("Life is going well, I feel happy and positive",      "Normal"),
    ]
    all_correct = True
    for text, expected in checks:
        pred = predictor.predict(text)
        ok = pred["label_raw"] == expected
        if not ok:
            all_correct = False
        status = "✓" if ok else "✗"
        logger.info(
            f"  {status} '{text[:50]}' → {pred['label']} ({pred['confidence']:.1%})"
        )

    logger.info("\n" + "=" * 55)
    logger.info("  Fast Training Complete!")
    logger.info(f"  Best Val F1 : {best_f1:.4f}")
    logger.info(f"  Test F1     : {test_f1:.4f}")
    logger.info(f"  Sanity      : {'ALL CORRECT ✓' if all_correct else 'Some wrong'}")
    logger.info(f"  Model saved : {FAST_SAVE_PATH}")
    logger.info("=" * 55)


if __name__ == "__main__":
    main()
