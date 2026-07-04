# FraudScanner — Anomaly Detection Pipeline

An end-to-end anomaly detection pipeline built with Python that ingests credit card transaction data, trains an **Isolation Forest** model to flag suspicious transactions, and exports the results to a **SQLite** database for review.

## How It Works

The pipeline runs in 4 phases:

1. **Ingestion** — Reads ~284K transactions from CSV in memory-safe chunks
2. **Engineering** — Audits data quality, scales `Time` and `Amount` features using RobustScaler
3. **Detection** — Trains an Isolation Forest model to identify anomalous patterns
4. **Export** — Filters flagged transactions and writes them to a SQLite database

## Project Structure

```
Anomaly-Scanner/
├── config.py            # Paths, hyperparameters, constants
├── ingestion.py         # Chunked CSV loading
├── engineering.py       # Data audit + feature scaling
├── anomaly_engine.py    # IsolationForest training
├── export.py            # Filter anomalies + SQLite export
├── pipeline.py          # Main entry point (orchestrator)
├── requirements.txt     # Python dependencies
├── .gitignore
└── db/
    └── alerts.db        # Generated — flagged transactions
```

## Dataset

The dataset is **not included** in this repo (~150 MB). Download it from Kaggle:

👉 [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

Place the downloaded `creditcard.csv` in the project root before running.

## Setup

```bash
# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# Install dependencies
pip install -r requirements.txt
```

## Usage

```bash
python pipeline.py
```

### Sample Output

```
> PHASE 1 -- Data Ingestion
  Loaded 284807 rows x 31 columns (67.36 MB)

> PHASE 2 -- Data Engineering
  No missing values.
  Scaling ['Time', 'Amount'] with RobustScaler.

> PHASE 3 -- Anomaly Detection (IsolationForest)
  Normal: 284522 | Anomalies: 285 (0.100%)

> PHASE 4 -- Routing & Database Export
  Exported 285 rows -> 'investigation_queue'

  Pipeline Complete
  Runtime   : ~6 seconds
  Anomalies : 285
```

The flagged transactions are saved to `db/alerts.db` in the `investigation_queue` table.

## Configuration

Edit `config.py` to tune the model:

| Parameter | Default | Description |
|---|---|---|
| `contamination` | `0.001` | Expected proportion of anomalies |
| `n_estimators` | `150` | Number of trees in the forest |
| `random_state` | `42` | Seed for reproducibility |
| `n_jobs` | `-1` | CPU cores to use (`-1` = all) |

## Tech Stack

- **Python 3.9+**
- **Pandas** / **NumPy** — data manipulation
- **Scikit-learn** — IsolationForest, RobustScaler
- **SQLite3** — lightweight database for results
