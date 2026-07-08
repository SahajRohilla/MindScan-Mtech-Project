# config.py

# ── Model ──────────────────────────────────────────
MODEL_NAME   = "mental-bert-base-uncased"
NUM_LABELS   = 4
LABEL_NAMES  = ["Depression", "Anxiety", "PTSD", "Normal"]
LABEL2ID     = {"Depression": 0, "Anxiety": 1, "PTSD": 2, "Normal": 3}
ID2LABEL     = {0: "Depression", 1: "Anxiety", 2: "PTSD", 3: "Normal"}

# ── Training ───────────────────────────────────────
MAX_SEQ_LEN  = 512
STRIDE       = 128
BATCH_SIZE   = 16
EVAL_BATCH   = 32
EPOCHS       = 5
LR           = 2e-5
WEIGHT_DECAY = 0.01
DROPOUT      = 0.1
WARMUP_RATIO = 0.1
PATIENCE     = 2

# ── Dataset ────────────────────────────────────────
TRAIN_RATIO  = 0.70
VAL_RATIO    = 0.15
TEST_RATIO   = 0.15
SEED         = 42

# ── Severity ───────────────────────────────────────
SEVERITY_LABELS     = ["Mild", "Moderate", "Severe"]
UNCERTAINTY_THRESH  = 0.65
TOP_K_SHAP          = 15

# ── Paths ──────────────────────────────────────────
DATA_DIR            = "data/"
MODEL_DIR           = "models/"
OUTPUT_DIR          = "outputs/"
BIOBERT_SAVE_PATH   = "models/biobert_finetuned"
SEVERITY_SAVE_PATH  = "models/severity_classifier/"

# ── API ────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000

