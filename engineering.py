import logging
import pandas as pd
from sklearn.preprocessing import RobustScaler
from config import COLUMNS_TO_SCALE, TARGET_COLUMN

logger = logging.getLogger(__name__)


def audit_data(df: pd.DataFrame) -> None:
    logger.info("Running data quality audit...")
    null_counts = df.isnull().sum()
    total_nulls = null_counts.sum()

    if total_nulls == 0:
        logger.info("  No missing values.")
    else:
        logger.warning("  Missing values found:")
        for col, count in null_counts[null_counts > 0].items():
            logger.warning("    %s -> %d nulls", col, count)

    dup_count = df.duplicated().sum()
    if dup_count > 0:
        logger.info("  %d duplicate rows (kept).", dup_count)
    else:
        logger.info("  No duplicates.")

    logger.info("  Shape: %d x %d", *df.shape)
    logger.info("  Dtypes: %s", dict(df.dtypes.value_counts()))


def scale_features(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Scaling %s with RobustScaler.", COLUMNS_TO_SCALE)

    scaler = RobustScaler()
    df[COLUMNS_TO_SCALE] = scaler.fit_transform(df[COLUMNS_TO_SCALE])

    for col in COLUMNS_TO_SCALE:
        logger.info(
            "  %s -> mean=%.4f std=%.4f min=%.4f max=%.4f",
            col, df[col].mean(), df[col].std(), df[col].min(), df[col].max(),
        )

    return df


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    if TARGET_COLUMN in df.columns:
        logger.info("Dropping '%s' for unsupervised training.", TARGET_COLUMN)
        df = df.drop(columns=[TARGET_COLUMN])
    return df
