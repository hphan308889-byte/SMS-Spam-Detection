
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
FIGURE_DIR = PROJECT_ROOT / "reports" / "figures"

RANDOM_STATE = 42
TEST_SIZE = 0.15
CV_FOLDS = 5
MAX_FEATURES = 5000
NGRAM_RANGE = (1, 2)
TOKEN_PATTERN = r"(?u)\b\w+\b|[£$€!%]"

DEFAULT_DATA_CANDIDATES = [
    RAW_DATA_DIR / "SMSSpamCollection",
    RAW_DATA_DIR / "spam.csv",
    RAW_DATA_DIR / "sms_spam.csv",
]

ABAYOMI_DATA_ZIP = RAW_DATA_DIR / "SMS-Spam-Dataset-main.zip"
