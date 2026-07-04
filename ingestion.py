import logging
import pandas as pd
from config import RAW_CSV_PATH

logger = logging.getLogger(__name__)


def load_data(filepath: str = RAW_CSV_PATH, chunk_size: int = 50_000) -> pd.DataFrame:
    logger.info("Loading data from: %s", filepath)

    chunks: list[pd.DataFrame] = []
    reader = pd.read_csv(filepath, chunksize=chunk_size)

    for i, chunk in enumerate(reader):
        chunks.append(chunk)
        logger.debug("  Chunk %d (%d rows)", i + 1, len(chunk))

    df = pd.concat(chunks, ignore_index=True)
    logger.info(
        "Loaded %d rows x %d columns (%.2f MB)",
        len(df), len(df.columns),
        df.memory_usage(deep=True).sum() / 1_048_576,
    )
    return df
