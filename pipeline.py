import logging
import sys
import time
from config import LOG_FORMAT, LOG_DATE_FORMAT, RAW_CSV_PATH, TARGET_COLUMN

from ingestion import load_data
from engineering import audit_data, scale_features, prepare_features
from anomaly_engine import train_model
from export import filter_anomalies, export_to_sqlite


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        datefmt=LOG_DATE_FORMAT,
        stream=sys.stdout,
    )


def run_pipeline() -> None:
    logger = logging.getLogger("FraudScanner")
    t0 = time.perf_counter()

    logger.info("=" * 60)
    logger.info("  FraudScanner Pipeline -- Starting")
    logger.info("=" * 60)

    # Ingestion
    logger.info("")
    logger.info("> PHASE 1 -- Data Ingestion")
    logger.info("-" * 40)
    raw_df = load_data(RAW_CSV_PATH)

    # Engineering
    logger.info("")
    logger.info("> PHASE 2 -- Data Engineering")
    logger.info("-" * 40)
    audit_data(raw_df)

    true_labels = raw_df[TARGET_COLUMN].copy() if TARGET_COLUMN in raw_df.columns else None

    scaled_df = scale_features(raw_df)
    feature_df = prepare_features(scaled_df)

    # Anomaly detection
    logger.info("")
    logger.info("> PHASE 3 -- Anomaly Detection (IsolationForest)")
    logger.info("-" * 40)
    scored_df, model = train_model(feature_df)

    if true_labels is not None:
        _validate_against_labels(scored_df, true_labels, logger)

    # Export
    logger.info("")
    logger.info("> PHASE 4 -- Routing & Database Export")
    logger.info("-" * 40)
    anomalies = filter_anomalies(scored_df)
    db_path = export_to_sqlite(anomalies)

    elapsed = time.perf_counter() - t0
    logger.info("")
    logger.info("=" * 60)
    logger.info("  Pipeline Complete")
    logger.info("  Runtime   : %.2f seconds", elapsed)
    logger.info("  Rows      : %d", len(scored_df))
    logger.info("  Anomalies : %d", len(anomalies))
    logger.info("  DB file   : %s", db_path)
    logger.info("=" * 60)


def _validate_against_labels(scored_df, true_labels, logger) -> None:
    flagged = scored_df["Anomaly_Score"] == -1
    actual_fraud = true_labels == 1

    tp = (flagged & actual_fraud).sum()
    total_fraud = actual_fraud.sum()
    total_flagged = flagged.sum()

    recall = tp / total_fraud * 100 if total_fraud > 0 else 0
    precision = tp / total_flagged * 100 if total_flagged > 0 else 0

    logger.info("")
    logger.info("Validation vs ground truth:")
    logger.info("  Known fraud : %d", total_fraud)
    logger.info("  Flagged     : %d", total_flagged)
    logger.info("  Caught      : %d", tp)
    logger.info("  Recall      : %.2f%%", recall)
    logger.info("  Precision   : %.2f%%", precision)


if __name__ == "__main__":
    configure_logging()
    run_pipeline()
