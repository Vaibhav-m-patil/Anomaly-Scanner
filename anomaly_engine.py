import logging
import pandas as pd
from sklearn.ensemble import IsolationForest
from config import ISO_FOREST_PARAMS

logger = logging.getLogger(__name__)


def train_model(df: pd.DataFrame) -> tuple[pd.DataFrame, IsolationForest]:
    logger.info("IsolationForest params: %s", ISO_FOREST_PARAMS)
    model = IsolationForest(**ISO_FOREST_PARAMS)

    logger.info("Training on %d samples x %d features...", *df.shape)
    model.fit(df)

    predictions = model.predict(df)
    df = df.copy()
    df["Anomaly_Score"] = predictions

    n_anomalies = (predictions == -1).sum()
    n_normal = (predictions == 1).sum()
    pct = n_anomalies / len(predictions) * 100

    logger.info("Normal: %d | Anomalies: %d (%.3f%%)", n_normal, n_anomalies, pct)

    return df, model
