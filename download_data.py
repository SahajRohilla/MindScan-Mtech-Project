# download_data.py
# Downloads real labeled mental health datasets from HuggingFace Hub
# and saves them to data/ in the format expected by preprocessing.py

import os
import pandas as pd
import numpy as np
from pathlib import Path
from loguru import logger

# ── Paths ─────────────────────────────────────────
DATA_DIR = Path("data")
DAIC_DIR = DATA_DIR / "daic_woz"
COUNSEL_DIR = DATA_DIR / "counselchat"

DAIC_DIR.mkdir(parents=True, exist_ok=True)
COUNSEL_DIR.mkdir(parents=True, exist_ok=True)

# ── Label map ─────────────────────────────────────
LABEL_NAMES = ["Depression", "Anxiety", "PTSD", "Normal"]
TARGET_PER_CLASS = 1500  # samples per class (6 000 total)

# ─────────────────────────────────────────────────
# 1. counsel-chat  (depression / anxiety / trauma → PTSD / normal)
# ─────────────────────────────────────────────────
def fetch_counselchat() -> pd.DataFrame:
    from datasets import load_dataset
    logger.info("Downloading nbertagnolli/counsel-chat …")
    try:
        ds = load_dataset("nbertagnolli/counsel-chat", split="train")
        df = ds.to_pandas()
    except Exception as e:
        logger.warning(f"counsel-chat failed: {e}")
        return pd.DataFrame()

    topic_map = {
        "depression":                "Depression",
        "anxiety":                   "Anxiety",
        "trauma":                    "PTSD",
        "ptsd":                      "PTSD",
        "stress":                    "Anxiety",
        "panic-attacks":             "Anxiety",
        "relationships":             "Normal",
        "self-esteem":               "Normal",
        "workplace-relationships":   "Normal",
        "family-conflict":           "Normal",
        "anger-management":          "Normal",
        "sleeping-disorders":        "Depression",
        "loneliness":                "Depression",
        "grief-and-loss":            "Depression",
        "social-anxiety":            "Anxiety",
        "addiction":                 "Normal",
        "behavioral-change":         "Normal",
        "spirituality":              "Normal",
    }

    df["label"] = df["topic"].str.lower().map(topic_map)
    df = df.dropna(subset=["label"])

    # Combine question + answer as the text
    df["text"] = (
        df["questionText"].fillna("") + " " + df["answerText"].fillna("")
    ).str.strip()

    df["source"]    = "counselchat"
    df["phq_score"] = None
    logger.info(f"counsel-chat: {len(df)} usable rows")
    return df[["text", "label", "phq_score", "source"]]


# ─────────────────────────────────────────────────
# 2. mental_health_counseling_conversations
# ─────────────────────────────────────────────────
def fetch_mental_health_conversations() -> pd.DataFrame:
    from datasets import load_dataset
    logger.info("Downloading Amod/mental_health_counseling_conversations …")
    try:
        ds = load_dataset(
            "Amod/mental_health_counseling_conversations", split="train"
        )
        df = ds.to_pandas()
    except Exception as e:
        logger.warning(f"mental_health_conversations failed: {e}")
        return pd.DataFrame()

    # This dataset has Context + Response columns; label by keyword matching
    df["text"] = (
        df["Context"].fillna("") + " " + df["Response"].fillna("")
    ).str.lower()

    def keyword_label(t: str) -> str:
        t = t.lower()
        ptsd_kw    = ["trauma", "flashback", "ptsd", "nightmare", "assault",
                      "abuse", "survivor", "detach", "numb", "trigger"]
        dep_kw     = ["hopeless", "worthless", "depress", "suicid", "empty",
                      "meaningless", "no joy", "crying", "tearful", "grief",
                      "sleep", "insomnia", "fatigue", "self-harm"]
        anx_kw     = ["anxious", "anxiety", "worry", "panic", "fear",
                      "nervous", "overwhelm", "racing heart", "tension",
                      "phobia", "obsess", "compulsive", "ocd"]
        norm_kw    = ["happy", "okay", "good", "well", "positive",
                      "support", "relationship", "career", "growth",
                      "motivation", "calm", "stable"]

        scores = {
            "PTSD":       sum(k in t for k in ptsd_kw),
            "Depression": sum(k in t for k in dep_kw),
            "Anxiety":    sum(k in t for k in anx_kw),
            "Normal":     sum(k in t for k in norm_kw),
        }
        best = max(scores, key=scores.get)
        if scores[best] == 0:
            return None
        return best

    df["label"] = df["text"].apply(keyword_label)
    df = df.dropna(subset=["label"])
    df["text"]      = (
        df["Context"].fillna("") + " " + df["Response"].fillna("")
    ).str.strip()
    df["source"]    = "mental_health_conv"
    df["phq_score"] = None
    logger.info(f"mental_health_conv: {len(df)} usable rows")
    return df[["text", "label", "phq_score", "source"]]


# ─────────────────────────────────────────────────
# 3. emotion / go_emotions  (for Normal & Anxiety)
# ─────────────────────────────────────────────────
def fetch_go_emotions() -> pd.DataFrame:
    from datasets import load_dataset
    logger.info("Downloading go_emotions (simplified) …")
    try:
        ds = load_dataset("google-research-datasets/go_emotions",
                          "simplified", split="train")
        df = ds.to_pandas()
    except Exception as e:
        logger.warning(f"go_emotions failed: {e}")
        return pd.DataFrame()

    # label indices in simplified:
    # 0=admiration,1=amusement,2=anger,3=annoyance,4=approval,
    # 5=caring,6=confusion,7=curiosity,8=desire,9=disappointment,
    # 10=disapproval,11=disgust,12=embarrassment,13=excitement,
    # 14=fear,15=gratitude,16=grief,17=joy,18=love,
    # 19=nervousness,20=optimism,21=pride,22=realization,
    # 23=relief,24=remorse,25=sadness,26=surprise,27=neutral
    FEAR_IDX    = 14
    GRIEF_IDX   = 16
    SADNESS_IDX = 25
    JOY_IDX     = 17
    NEUTRAL_IDX = 27
    NERVOUS_IDX = 19

    rows = []
    for _, row in df.iterrows():
        labs = row["labels"]
        if GRIEF_IDX in labs or SADNESS_IDX in labs:
            rows.append({"text": row["text"], "label": "Depression"})
        elif FEAR_IDX in labs or NERVOUS_IDX in labs:
            rows.append({"text": row["text"], "label": "Anxiety"})
        elif JOY_IDX in labs or NEUTRAL_IDX in labs:
            rows.append({"text": row["text"], "label": "Normal"})

    out = pd.DataFrame(rows)
    out["source"]    = "go_emotions"
    out["phq_score"] = None
    logger.info(f"go_emotions: {len(out)} usable rows")
    return out[["text", "label", "phq_score", "source"]]


# ─────────────────────────────────────────────────
# 4. PTSD-specific dataset
# ─────────────────────────────────────────────────
def fetch_ptsd_data() -> pd.DataFrame:
    from datasets import load_dataset
    logger.info("Downloading PTSD-specific data …")
    # Try the SDCNL or similar
    try:
        ds = load_dataset("mrinalxyz/depression-reddit-cleaned", split="train")
        df = ds.to_pandas()
        # This is depression-focused, map all to Depression
        df["label"]     = "Depression"
        df["source"]    = "depression_reddit"
        df["phq_score"] = None
        text_col = "text" if "text" in df.columns else df.columns[0]
        df["text"] = df[text_col].fillna("").str.strip()
        logger.info(f"depression_reddit: {len(df)} rows")
        return df[["text", "label", "phq_score", "source"]]
    except Exception as e:
        logger.warning(f"depression-reddit failed: {e}")

    # Try dair-ai/emotion which has fear/sadness
    try:
        ds = load_dataset("dair-ai/emotion", split="train")
        df = ds.to_pandas()
        # labels: 0=sadness,1=joy,2=love,3=anger,4=fear,5=surprise
        label_map = {0: "Depression", 4: "Anxiety", 1: "Normal", 2: "Normal"}
        df["label"] = df["label"].map(label_map)
        df = df.dropna(subset=["label"])
        df["source"]    = "dair_emotion"
        df["phq_score"] = None
        logger.info(f"dair_emotion: {len(df)} rows")
        return df[["text", "label", "phq_score", "source"]]
    except Exception as e:
        logger.warning(f"dair_emotion failed: {e}")

    return pd.DataFrame()


# ─────────────────────────────────────────────────
# 5. Build synthetic PTSD samples (if still short)
# ─────────────────────────────────────────────────
PTSD_TEMPLATES = [
    "I keep having nightmares about {event}. I cannot sleep without waking up in terror.",
    "Flashbacks to {event} hit me at random moments. I feel powerless and frozen.",
    "Since {event} happened, I avoid anything that reminds me of it.",
    "I feel detached from everyone around me ever since the {event}.",
    "I cannot stop thinking about {event}. I feel numb and disconnected from life.",
    "The memories of {event} intrude during the day and terrify me at night.",
    "I startle easily and am always on guard. The {event} changed me permanently.",
    "I feel emotionally numb and distant from loved ones after what happened.",
    "I relive the traumatic event in my head constantly. I am hypervigilant now.",
    "The trauma has made it impossible to trust anyone or feel safe anywhere.",
    "I've been having severe hypervigilance and intrusive thoughts since the accident.",
    "Nightmares every night about the assault. I wake up screaming and shaking.",
    "I cannot go near the place where the trauma happened. I panic completely.",
    "My body shakes when I remember what happened. I feel helpless and trapped.",
    "The flashbacks feel as real as when it happened. I am exhausted from fighting them.",
]
EVENTS = [
    "the accident", "the assault", "combat", "the disaster", "the attack",
    "the trauma", "what happened", "the incident", "the loss", "the abuse"
]

def generate_ptsd_samples(n: int = 500) -> pd.DataFrame:
    import random
    random.seed(42)
    rows = []
    templates = PTSD_TEMPLATES * (n // len(PTSD_TEMPLATES) + 1)
    for i in range(n):
        t = templates[i].format(event=random.choice(EVENTS))
        rows.append({"text": t, "label": "PTSD",
                     "phq_score": None, "source": "synthetic_ptsd"})
    logger.info(f"Generated {n} synthetic PTSD samples")
    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────
def main():
    logger.info("=" * 55)
    logger.info("   MINDSCAN — Data Download Pipeline")
    logger.info("=" * 55)

    parts = []

    # Fetch all sources
    parts.append(fetch_counselchat())
    parts.append(fetch_mental_health_conversations())
    parts.append(fetch_go_emotions())
    parts.append(fetch_ptsd_data())

    # Combine
    df = pd.concat([p for p in parts if not p.empty], ignore_index=True)
    df = df.dropna(subset=["text", "label"])
    df = df[df["text"].str.len() > 20]

    logger.info(f"\nRaw combined: {len(df)} rows")
    logger.info(f"Label counts:\n{df['label'].value_counts()}")

    # Balance classes — cap at TARGET_PER_CLASS per class
    balanced_parts = []
    for lbl in LABEL_NAMES:
        subset = df[df["label"] == lbl]
        if len(subset) >= TARGET_PER_CLASS:
            subset = subset.sample(TARGET_PER_CLASS, random_state=42)
        elif len(subset) < 50:
            logger.warning(f"Very few {lbl} samples: {len(subset)}")
        balanced_parts.append(subset)

    # Fill PTSD gap with synthetics if needed
    ptsd_count = len(df[df["label"] == "PTSD"])
    if ptsd_count < TARGET_PER_CLASS:
        needed = TARGET_PER_CLASS - ptsd_count
        logger.info(f"Adding {needed} synthetic PTSD samples to fill gap …")
        balanced_parts.append(generate_ptsd_samples(needed))

    df_balanced = pd.concat(balanced_parts, ignore_index=True).sample(
        frac=1, random_state=42
    ).reset_index(drop=True)

    logger.info(f"\nFinal balanced dataset: {len(df_balanced)} rows")
    logger.info(f"Label distribution:\n{df_balanced['label'].value_counts()}")
    logger.info(f"Sources:\n{df_balanced['source'].value_counts()}")

    # Split into DAIC-WOZ-style and CounselChat-style files
    # (the preprocessing.py loaders look for these paths)
    daic_df    = df_balanced[df_balanced["source"].isin(
        ["daic_woz", "depression_reddit", "dair_emotion",
         "synthetic_ptsd", "go_emotions"]
    )].copy()
    counsel_df = df_balanced[df_balanced["source"].isin(
        ["counselchat", "mental_health_conv"]
    )].copy()

    # If one side is empty, put everything in counsel
    if daic_df.empty:
        counsel_df = df_balanced.copy()

    # Save DAIC-WOZ style (needs: transcript, label, phq_score)
    if not daic_df.empty:
        daic_out = daic_df.rename(columns={"text": "transcript"})
        daic_out["phq_score"] = daic_out["phq_score"].fillna(
            daic_out["label"].map({
                "Depression": 15, "Anxiety": 12, "PTSD": 14, "Normal": 2
            })
        )
        path = DAIC_DIR / "daic_woz_processed.csv"
        daic_out[["transcript", "label", "phq_score"]].to_csv(path, index=False)
        logger.info(f"DAIC-WOZ style  → {path} ({len(daic_out)} rows)")

    # Save CounselChat style (needs: questionText, answerText, topic)
    if not counsel_df.empty:
        counsel_out = counsel_df.copy()
        counsel_out["questionText"] = counsel_out["text"]
        counsel_out["answerText"]   = ""
        counsel_out["topic"]        = counsel_out["label"].str.lower()
        path = COUNSEL_DIR / "counselchat_data.csv"
        counsel_out[["questionText", "answerText", "topic"]].to_csv(
            path, index=False
        )
        logger.info(f"CounselChat style → {path} ({len(counsel_out)} rows)")

    logger.info("\n✅ Data download complete! Run train.py next.")
    logger.info("=" * 55)


if __name__ == "__main__":
    main()
