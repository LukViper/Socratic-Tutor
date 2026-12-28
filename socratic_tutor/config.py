import os
from pathlib import Path

LOW_MEMORY = os.environ.get("TUTOR_LOW_MEMORY", "").strip().lower() in {"1", "true", "yes"}

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
DB_PATH = Path(os.environ["TUTOR_DB_PATH"]) if os.environ.get("TUTOR_DB_PATH") else DATA_DIR / "tutor.db"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
NLI_MODEL = "typeform/distilbert-base-uncased-mnli"
SPACY_MODEL = "en_core_web_sm"

HISTORY_TURNS = 8
MASTERY_KNOWN = 0.7
MASTERY_MISSING = 0.45
LOW_CONFIDENCE = 0.45
SIMILARITY_CORRECT = 0.62
SIMILARITY_PARTIAL = 0.42
HINT_AFTER_PROBES = 2
