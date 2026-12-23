# FeedStorm — Smart Building Energy Optimization & 3D Power Supply Twin

A connected ML system, Tamil Nadu EB (TNEB) tariff engine, SQLite database, FastAPI backend, Gemini + MCP AI advisor, and interactive Three.js 3D campus power-supply twin.

## Folder Structure

```text
Ai educator/
├── app/                         # Active application
│   ├── main.py                  # FastAPI REST backend & OAuth routes
│   ├── db.py                    # SQLite schema, indexes & safe migrations
│   ├── auth.py                  # PBKDF2 auth, signed cookies & Google/GitHub OAuth
│   ├── tneb_tariff.py           # Tamil Nadu EB (LT-IA, LT-V, HT-III ToD) tariff engine
│   ├── train_models.py          # 4-helper chained ML training, explainability & DB loader
│   ├── custom_ml.py             # On-the-fly ML pipeline for user-uploaded CSV/XLSX files
│   ├── mcp_server.py            # FeedStorm MCP Server & What-If simulation engine
│   ├── gemini_mcp.py            # Google Gemini <-> MCP stdio bridge (with fallback mode)
│   ├── verify_api.py            # End-to-end SQLite & HTTP endpoint verification script
│   ├── data/
│   │   ├── smart_building.db    # Active SQLite database (8 normalized tables)
│   │   ├── primary_dataset.xlsx # Primary 5-building dataset (B001-B005)
│   │   ├── tneb_buildings_dataset.csv # Enriched dataset with ML predictions & TNEB rates
│   │   └── bdg2_office_subset.csv     # Extracted 5 real BDG2 office buildings
│   ├── artifacts/
│   │   ├── models.joblib        # Saved scikit-learn models
│   │   └── metrics.json         # Evaluation metrics, EDA stats, explainability & scores
│   └── static/                  # Frontend (landing.html, index.html, ai_widget.js)
├── docs/                        # Reference notes, feature catalogue & report PDF
├── archive_datasets/            # Raw / reference source datasets (including BDG2)
├── MODEL_CARD.md                # Model card, dataset provenance, fairness & limitations
├── requirements.txt             # Pinned Python dependencies
├── render.yaml                  # Render deployment configuration
├── Procfile                     # Railway / Heroku start command
└── .venv/                       # Python virtual environment
```

## Quick Start (Reproducible Setup)

1. **Create and activate a virtual environment, then install pinned dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. **Train models, compute explainability/metrics, and build the SQLite database:**
   ```powershell
   .\.venv\Scripts\python.exe -m app.train_models
   ```

3. **Start the live dashboard & API server:**
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
   ```
   Open **http://127.0.0.1:8000** (Landing) or **http://127.0.0.1:8000/twin** (3D Digital Twin).

4. **Verify database & endpoints (while server is running):**
   ```powershell
   .\.venv\Scripts\python.exe -m app.verify_api
   ```

## Prototype Deployment (Render / Railway)

1. Push to GitHub and connect the repo on **Render** (`render.yaml` included) or **Railway** (`Procfile` included).
2. Set environment variables on your host:
   - `SESSION_SECRET` (random string)
   - `BASE_URL` (e.g. `https://feedstorm.onrender.com`)
   - `GEMINI_API_KEY` (optional, for Gemini + MCP chat)
   - `GOOGLE_CLIENT_ID` / `GOOGLE_CLIENT_SECRET` & `GITHUB_CLIENT_ID` / `GITHUB_CLIENT_SECRET` (optional OAuth)
3. Start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
