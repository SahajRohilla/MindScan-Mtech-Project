# train.py

import os
import json
import torch
import numpy as np
import torch.nn.functional as F
from torch.utils.data import DataLoader
from loguru import logger

from config import *
from modules.preprocessing import (
    build_dataset,
    split_dataset,
    MindScanTokenizer,
    MindScanDataset
)
from modules.model import (
    MindScanClassifier,
    MindScanTrainer,
    MindScanPredictor
)
from modules.evaluation import (
    compute_metrics,
    print_report,
    plot_confusion_matrix,
    BaselineEvaluator,
    cross_validate,
    plot_comparison
)


def main():
    logger.info("=" * 55)
    logger.info("   MINDSCAN — Training Pipeline")
    logger.info("=" * 55)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR,  exist_ok=True)

    # ── STEP 1: Load Data ─────────────────────────
    logger.info("\n[1/6] Loading data...")

    df               = build_dataset()
    train, val, test = split_dataset(df)

    tokenizer = MindScanTokenizer(MODEL_NAME)

    train_ds = MindScanDataset(
        train["text"].tolist(),
        train["label_id"].tolist(),
        tokenizer
    )
    val_ds = MindScanDataset(
        val["text"].tolist(),
        val["label_id"].tolist(),
        tokenizer
    )
    test_ds = MindScanDataset(
        test["text"].tolist(),
        test["label_id"].tolist(),
        tokenizer
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=2
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=EVAL_BATCH,
        shuffle=False
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=EVAL_BATCH,
        shuffle=False
    )

    logger.info(
        f"Loaders ready | "
        f"Train: {len(train_ds)} | "
        f"Val: {len(val_ds)} | "
        f"Test: {len(test_ds)}"
    )

    # ── STEP 2: Fine-tune BioBERT ─────────────────
    logger.info("\n[2/6] Fine-tuning BioBERT...")

    model   = MindScanClassifier(MODEL_NAME, NUM_LABELS)
    trainer = MindScanTrainer(
        model,
        train["label_id"].tolist()
    )
    history = trainer.train(
        train_loader,
        val_loader,
        BIOBERT_SAVE_PATH
    )

    # Save training history
    history_path = os.path.join(
        OUTPUT_DIR, "training_history.json"
    )
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    logger.info(f"Training history saved → {history_path}")

    # ── STEP 3: Plot Training Curves ──────────────
    logger.info("\n[3/6] Plotting training curves...")
    _plot_training_curves(history)

    # ── STEP 4: Evaluate BioBERT on Test Set ──────
    logger.info("\n[4/6] Evaluating BioBERT on test set...")

    device    = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    predictor = MindScanPredictor(BIOBERT_SAVE_PATH)
    predictor.model.eval()

    all_preds  = []
    all_labels = []
    all_probs  = []

    with torch.no_grad():
        for batch in test_loader:
            ids   = batch["input_ids"].to(device)
            mask  = batch["attention_mask"].to(device)
            labs  = batch["labels"].numpy()

            out   = predictor.model(
                input_ids=ids,
                attention_mask=mask
            )
            preds = torch.argmax(
                out.logits, dim=1
            ).cpu().numpy()
            probs = F.softmax(
                out.logits, dim=1
            ).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(labs)
            all_probs.extend(probs)

    # Metrics
    biobert_metrics = compute_metrics(
        all_labels,
        all_preds,
        np.array(all_probs)
    )
    biobert_metrics["model"] = "MINDSCAN (BioBERT)"

    print_report(
        all_labels, all_preds,
        "MINDSCAN (BioBERT)"
    )
    plot_confusion_matrix(
        all_labels, all_preds,
        model_name="MINDSCAN (BioBERT)",
        save_path=os.path.join(
            OUTPUT_DIR, "confusion_matrix.png"
        )
    )

    logger.info("\n" + "─" * 40)
    logger.info("BioBERT Results:")
    logger.info(f"  Accuracy  : {biobert_metrics['accuracy']}")
    logger.info(f"  F1 Macro  : {biobert_metrics['f1_macro']}")
    logger.info(f"  AUC-ROC   : {biobert_metrics.get('auc_roc', 'N/A')}")
    logger.info("─" * 40)

    # ── STEP 5: Baseline Comparison ───────────────
    logger.info("\n[5/6] Running baselines...")

    baseline = BaselineEvaluator(
        train["text"].tolist(),
        train["label_id"].tolist(),
        test["text"].tolist(),
        test["label_id"].tolist()
    )
    baseline_df = baseline.run_all()

    logger.info(
        f"\nBaseline Results:\n"
        f"{baseline_df[['f1_macro','accuracy']].to_string()}"
    )

    # Cross-validation
    cv = cross_validate(
        train["text"].tolist(),
        train["label_id"].tolist()
    )
    logger.info(
        f"CV: {cv['mean_f1']} ± {cv['std_f1']}"
    )

    # Comparison chart
    all_results = {
        "MINDSCAN (BioBERT)": biobert_metrics,
    }
    for model_name in baseline_df.index:
        all_results[model_name] = (
            baseline_df.loc[model_name].to_dict()
        )

    plot_comparison(
        all_results,
        save_path=os.path.join(
            OUTPUT_DIR, "model_comparison.png"
        )
    )

    # ── STEP 6: Save Final Results ────────────────
    logger.info("\n[6/6] Saving results...")

    final = {
        "biobert":    biobert_metrics,
        "baselines":  baseline_df.to_dict(),
        "cv_results": cv
    }
    results_path = os.path.join(
        OUTPUT_DIR, "final_results.json"
    )
    with open(results_path, "w") as f:
        json.dump(final, f, indent=2)

    logger.info("\n" + "=" * 55)
    logger.info("   MINDSCAN Training Complete!")
    logger.info(
        f"   F1 Macro  : {biobert_metrics['f1_macro']}"
    )
    logger.info(
        f"   Model     : {BIOBERT_SAVE_PATH}"
    )
    logger.info(
        f"   Results   : {OUTPUT_DIR}"
    )
    logger.info("=" * 55)


# ── TRAINING CURVES PLOT ──────────────────────────

def _plot_training_curves(history: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Loss
    axes[0].plot(
        epochs, history["train_loss"],
        "b-o", label="Train Loss"
    )
    axes[0].plot(
        epochs, history["val_loss"],
        "r-o", label="Val Loss"
    )
    axes[0].set_title(
        "Loss per Epoch",
        fontsize=13, fontweight="bold"
    )
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()

    # F1
    axes[1].plot(
        epochs, history["val_f1"],
        "g-o", label="Val F1 (Macro)"
    )
    axes[1].axhline(
        0.9, color="red",
        linestyle="--", linewidth=1,
        label="Target F1 = 0.90"
    )
    axes[1].set_title(
        "Validation F1 per Epoch",
        fontsize=13, fontweight="bold"
    )
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("F1 Score")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend()

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "training_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Training curves saved → {path}")


if __name__ == "__main__":
    main()