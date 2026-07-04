import logging
import os
import sqlite3
import pandas as pd
from config import DB_DIR, DB_PATH, SQL_TABLE_NAME

logger = logging.getLogger(__name__)


def filter_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    anomalies = df[df["Anomaly_Score"] == -1].copy()
    logger.info(
        "Filtered %d normal -> kept %d anomalies.",
        len(df) - len(anomalies), len(anomalies),
    )
    return anomalies


def export_to_sqlite(anomalies: pd.DataFrame) -> str:
    os.makedirs(DB_DIR, exist_ok=True)

    logger.info("Writing to SQLite: %s", DB_PATH)
    conn = sqlite3.connect(DB_PATH)

    try:
        anomalies.to_sql(SQL_TABLE_NAME, conn, if_exists="replace", index=False)
        logger.info("Exported %d rows -> '%s'", len(anomalies), SQL_TABLE_NAME)

        cursor = conn.execute(f"SELECT COUNT(*) FROM {SQL_TABLE_NAME}")
        row_count = cursor.fetchone()[0]
        logger.info("  Verified: %d rows", row_count)
    finally:
        conn.close()

    return DB_PATH
