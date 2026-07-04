import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_DIR = os.path.join(BASE_DIR, "db")

RAW_CSV_PATH = os.path.join(BASE_DIR, "creditcard.csv")
DB_PATH = os.path.join(DB_DIR, "alerts.db")

COLUMNS_TO_SCALE = ["Time", "Amount"]
V_FEATURES = [f"V{i}" for i in range(1, 29)]
TARGET_COLUMN = "Class"  # 1 = fraud

ISO_FOREST_PARAMS = {
    "n_estimators": 150,
    "max_samples": "auto",
    "contamination": 0.001,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": 0,
}

SQL_TABLE_NAME = "investigation_queue"

LOG_FORMAT = "[%(asctime)s] %(levelname)-8s %(name)s :: %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
