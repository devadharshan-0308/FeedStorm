# FeedStorm — Smart Building Energy Optimization & 3D Power Supply Twin

A connected ML system, SQLite database, FastAPI backend, and interactive Three.js 3D campus power-supply twin.

## Folder Structure

```text
Ai educator/
├── app/                         # Active application
│   ├── main.py                  # FastAPI REST backend
│   ├── db.py                    # SQLite schema & connection helpers
│   ├── train_models.py          # 4-helper chained ML training + DB loader
│   ├── verify_api.py            # SQLite & HTTP endpoint verification script
│   ├── data/
│   │   ├── smart_building.db    # Active SQLite database
│   │   ├── primary_dataset.xlsx # Primary 5-building dataset (B001-B005)
│   │   └── bdg2_office_subset.csv # Extracted 5 real BDG2 office buildings
│   ├── artifacts/
│   │   ├── models.joblib        # Saved scikit-learn models
│   │   └── metrics.json         # Evaluation metrics & Intelligence Scores
│   └── static/                  # Frontend (HTML, CSS, Three.js 3D, Chart.js)
├── docs/                        # Reference notes, feature catalogue & report PDF
├── archive_datasets/            # Unused / raw source datasets kept for reference
└── .venv/                       # Python virtual environment
```

## Quick Start

1. **Start the live dashboard & API server:**
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
   Open **http://127.0.0.1:8000** in your browser.

2. **Re-train models & rebuild SQLite database (optional):**
   ```powershell
   .\.venv\Scripts\python.exe -m app.train_models
   ```

3. **Verify database & endpoints:**
   ```powershell
   .\.venv\Scripts\python.exe -m app.verify_api
   ```
