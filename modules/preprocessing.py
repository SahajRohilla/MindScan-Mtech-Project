# modules/preprocessing.py

import re
import nltk
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Tuple
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer
from loguru import logger

import sys
sys.path.append("..")
from config import *

nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)


# ── 1. TEXT CLEANING ──────────────────────────────

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s\'\-\.]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def remove_stopwords(text: str) -> str:
    from nltk.corpus import stopwords
    stops = set(stopwords.words("english"))
    # Keep clinical negations — important for mental health text
    keep  = {"no","not","never","none","nothing",
              "cannot","don't","doesn't","didn't",
              "won't","wouldn't","couldn't","shouldn't"}
    stops -= keep
    return " ".join([w for w in text.split() if w not in stops])


# ── 2. TOKENIZER ──────────────────────────────────

class MindScanTokenizer:

    def __init__(self, model_name: str = MODEL_NAME):
        logger.info(f"Loading tokenizer: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.max_len   = MAX_SEQ_LEN
        self.stride    = STRIDE

    def tokenize_single(self, text: str) -> dict:
        return self.tokenizer(
            text,
            max_length=self.max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

    def tokenize_with_sliding_window(self, text: str) -> List[dict]:
        """For texts longer than 512 tokens."""
        tokens   = self.tokenizer(
            text, return_tensors="pt", add_special_tokens=False
        )
        input_ids = tokens["input_ids"][0]
        chunks    = []
        start     = 0
        total     = len(input_ids)

        while start < total:
            end = min(start + self.max_len - 2, total)

            chunk_ids = (
                [self.tokenizer.cls_token_id]
                + input_ids[start:end].tolist()
                + [self.tokenizer.sep_token_id]
            )

            pad_len       = self.max_len - len(chunk_ids)
            attn_mask     = [1] * len(chunk_ids) + [0] * pad_len
            chunk_ids     = chunk_ids + [self.tokenizer.pad_token_id] * pad_len

            chunks.append({
                "input_ids":      chunk_ids,
                "attention_mask": attn_mask
            })

            if end == total:
                break
            start += (self.max_len - 2 - self.stride)

        return chunks


# ── 3. DATASET LOADERS ────────────────────────────

def load_daic_woz() -> pd.DataFrame:
    path = Path(DATA_DIR) / "daic_woz" / "daic_woz_processed.csv"

    if not path.exists():
        logger.warning("DAIC-WOZ not found. Using sample data.")
        return _sample_daic_woz()

    df = pd.read_csv(path)
    df["text"]   = df["transcript"].apply(clean_text)
    df["source"] = "daic_woz"
    logger.info(f"DAIC-WOZ: {len(df)} samples loaded")
    return df[["text", "label", "phq_score", "source"]]


def load_counselchat() -> pd.DataFrame:
    path = Path(DATA_DIR) / "counselchat" / "counselchat_data.csv"

    if not path.exists():
        logger.warning("CounselChat not found. Using sample data.")
        return _sample_counselchat()

    topic_map = {
        "depression":              "Depression",
        "anxiety":                 "Anxiety",
        "trauma":                  "PTSD",
        "ptsd":                    "PTSD",
        "stress":                  "Anxiety",
        "relationships":           "Normal",
        "self-esteem":             "Normal",
        "workplace-relationships": "Normal",
    }

    df = pd.read_csv(path)
    df["label"] = df["topic"].str.lower().map(topic_map)
    df = df.dropna(subset=["label"])
    df["text"] = (
        df["questionText"].fillna("") + " " +
        df["answerText"].fillna("")
    ).apply(clean_text)
    df["source"]    = "counselchat"
    df["phq_score"] = None
    logger.info(f"CounselChat: {len(df)} samples loaded")
    return df[["text", "label", "phq_score", "source"]]


# ── 4. COMBINE DATASETS ───────────────────────────

def build_dataset() -> pd.DataFrame:
    daic    = load_daic_woz()
    counsel = load_counselchat()

    df = pd.concat([daic, counsel], ignore_index=True)
    df["label_id"] = df["label"].map(LABEL2ID)
    df = df.dropna(subset=["label_id"])
    df["label_id"] = df["label_id"].astype(int)

    logger.info(f"\nTotal samples: {len(df)}")
    logger.info(f"Label distribution:\n{df['label'].value_counts()}")
    return df


# ── 5. TRAIN / VAL / TEST SPLIT ───────────────────

def _stratified_split(df: pd.DataFrame, **kwargs):
    try:
        return train_test_split(
            df,
            stratify=df["label_id"],
            random_state=SEED,
            **kwargs
        )
    except ValueError as exc:
        logger.warning(
            "Stratified split failed (%s). Falling back to random split.",
            exc
        )
        logger.debug(
            "Label counts: %s",
            df["label_id"].value_counts().to_dict()
        )
        return train_test_split(
            df,
            random_state=SEED,
            **kwargs
        )


def split_dataset(df: pd.DataFrame):
    train_val, test = _stratified_split(
        df, test_size=TEST_RATIO
    )
    val_ratio = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
    train, val = _stratified_split(
        train_val, test_size=val_ratio
    )
    logger.info(f"Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True)
    )


# ── 6. PYTORCH DATASET ────────────────────────────

import torch
from torch.utils.data import Dataset

class MindScanDataset(Dataset):

    def __init__(self, texts: List[str], labels: List[int],
                 tokenizer: MindScanTokenizer):
        self.texts     = texts
        self.labels    = labels
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer.tokenize_single(self.texts[idx])
        return {
            "input_ids":      enc["input_ids"].squeeze(),
            "attention_mask": enc["attention_mask"].squeeze(),
            "labels":         torch.tensor(self.labels[idx], dtype=torch.long)
        }


# ── 7. SAMPLE DATA (when real data unavailable) ───

def _sample_daic_woz() -> pd.DataFrame:
    rows = [
        {"text": clean_text("I feel hopeless all the time. Nothing brings me joy anymore."),
         "label": "Depression", "phq_score": 18},
        {"text": clean_text("I have been feeling worthless and lost interest in everything."),
         "label": "Depression", "phq_score": 14},
        {"text": clean_text("Sleeping is very difficult. I wake up at 3am and cannot sleep."),
         "label": "Depression", "phq_score": 11},
        {"text": clean_text("I keep having flashbacks to the accident. Nightmares every night."),
         "label": "PTSD", "phq_score": 16},
        {"text": clean_text("I feel nervous and on edge constantly. Heart races for no reason."),
         "label": "Anxiety", "phq_score": 12},
        {"text": clean_text("I avoid crowded places because of fear. Panic attacks weekly."),
         "label": "Anxiety", "phq_score": 13},
        {"text": clean_text("Things have been going well. I feel happy and engaged with life."),
         "label": "Normal", "phq_score": 2},
        {"text": clean_text("Managing stress well lately with exercise and meditation."),
         "label": "Normal", "phq_score": 1},
    ]
    df = pd.DataFrame(rows)
    df["source"] = "daic_woz"
    return df


def _sample_counselchat() -> pd.DataFrame:
    rows = [
        {"text": clean_text("I cannot stop crying. Everything feels pointless and empty."),
         "label": "Depression"},
        {"text": clean_text("I worry constantly about everything even small things paralyze me."),
         "label": "Anxiety"},
        {"text": clean_text("Since the trauma I cannot trust anyone. I feel detached."),
         "label": "PTSD"},
        {"text": clean_text("I have been struggling with dark thoughts and very low self-worth."),
         "label": "Depression"},
        {"text": clean_text("My relationships are good and I feel supported by people around me."),
         "label": "Normal"},
        {"text": clean_text("Social situations make me extremely anxious so I avoid them all."),
         "label": "Anxiety"},
    ]
    df = pd.DataFrame(rows)
    df["source"]    = "counselchat"
    df["phq_score"] = None
    return df


# ── TEST ──────────────────────────────────────────

if __name__ == "__main__":
    df = build_dataset()
    train, val, test = split_dataset(df)

    tok = MindScanTokenizer()
    sample = "I feel hopeless and cannot sleep at night."
    enc = tok.tokenize_single(clean_text(sample))
    logger.info(f"Tokenized shape: {enc['input_ids'].shape}")
    logger.info("preprocessing.py OK!")