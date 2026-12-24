import os
import sqlite3
from contextlib import contextmanager

DB_PATH = os.path.join("app", "data", "smart_building.db")


@contextmanager
def get_conn():
    """Yield a SQLite connection with row_factory enabled."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    """Create all normalized tables, indexes, and safe schema migrations for PS 21."""
    with get_conn() as conn:
        cur = conn.cursor()
        cur.executescript(
            """
            CREATE TABLE IF NOT EXISTS buildings (
                building_id TEXT PRIMARY KEY,
                area_sqm REAL NOT NULL,
                floors INTEGER NOT NULL,
                tariff_inr REAL NOT NULL,
                intelligence_score REAL NOT NULL,
                score_energy_intensity REAL NOT NULL,
                score_hvac_alignment REAL NOT NULL,
                score_anomaly_health REAL NOT NULL,
                score_lighting_efficiency REAL NOT NULL,
                name TEXT,
                building_type TEXT DEFAULT 'Office',
                has_solar INTEGER DEFAULT 1,
                owner_user_id INTEGER,
                connection_type TEXT DEFAULT 'HT-III',
                sanctioned_kw REAL DEFAULT 0.0,
                contract_kva REAL DEFAULT 0.0
            );

            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL,
                provider TEXT NOT NULL DEFAULT 'local',
                password_hash TEXT,
                role TEXT NOT NULL DEFAULT 'user',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS tracking_requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                org_name TEXT NOT NULL,
                contact_name TEXT NOT NULL,
                email TEXT NOT NULL,
                building_type TEXT NOT NULL,
                area_sqm REAL NOT NULL,
                monthly_bill_inr REAL NOT NULL,
                has_solar INTEGER NOT NULL DEFAULT 0,
                goals_json TEXT NOT NULL,
                notes TEXT DEFAULT '',
                status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS hourly_readings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                building_id TEXT NOT NULL,
                hour INTEGER NOT NULL,
                is_weekend INTEGER NOT NULL,
                weather_condition TEXT NOT NULL,
                outdoor_temp_c REAL NOT NULL,
                outdoor_humidity_pct REAL NOT NULL,
                indoor_temp_c REAL NOT NULL,
                occupancy_count INTEGER NOT NULL,
                occupancy_rate REAL NOT NULL,
                hvac_on INTEGER NOT NULL,
                hvac_setpoint_c REAL NOT NULL,
                lighting_on INTEGER NOT NULL,
                hvac_kwh REAL NOT NULL,
                lighting_kwh REAL NOT NULL,
                plug_kwh REAL NOT NULL,
                total_kwh REAL NOT NULL,
                cost_inr REAL NOT NULL,
                anomaly_label INTEGER NOT NULL,
                anomaly_type TEXT NOT NULL,
                recommended_action TEXT NOT NULL,
                UNIQUE(building_id, timestamp)
            );

            CREATE TABLE IF NOT EXISTS ml_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                building_id TEXT NOT NULL,
                pred_occupancy REAL NOT NULL,
                pred_energy_kwh REAL NOT NULL,
                opt_energy_kwh REAL NOT NULL,
                opt_hvac_on INTEGER NOT NULL,
                opt_setpoint_c REAL NOT NULL,
                residual_kwh REAL NOT NULL,
                zscore_anomaly INTEGER NOT NULL,
                combined_anomaly INTEGER NOT NULL,
                UNIQUE(building_id, timestamp)
            );

            CREATE TABLE IF NOT EXISTS bdg2_validation (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                building_id TEXT NOT NULL,
                site_id TEXT NOT NULL,
                sqm REAL NOT NULL,
                air_temp_c REAL NOT NULL,
                actual_kwh REAL NOT NULL,
                predicted_kwh REAL NOT NULL
            );

            CREATE TABLE IF NOT EXISTS model_metrics (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                metric_group TEXT NOT NULL,
                payload_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS simulation_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                building_id TEXT NOT NULL,
                setpoint_delta_c REAL NOT NULL,
                empty_lighting_off INTEGER NOT NULL,
                empty_hvac_standby INTEGER NOT NULL,
                solar_offset_pct REAL NOT NULL,
                baseline_kwh REAL NOT NULL,
                simulated_grid_kwh REAL NOT NULL,
                kwh_saved REAL NOT NULL,
                cost_saved_inr REAL NOT NULL,
                co2_saved_kg REAL NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_readings_ts ON hourly_readings(timestamp);
            CREATE INDEX IF NOT EXISTS idx_readings_bldg_ts ON hourly_readings(building_id, timestamp);
            CREATE INDEX IF NOT EXISTS idx_preds_bldg_ts ON ml_predictions(building_id, timestamp);
            CREATE INDEX IF NOT EXISTS idx_bdg2_bldg_ts ON bdg2_validation(building_id, timestamp);
            CREATE INDEX IF NOT EXISTS idx_req_email ON tracking_requests(email);
            """
        )

        # Safe column migration for existing buildings table
        cols = {row["name"] for row in cur.execute("PRAGMA table_info(buildings)").fetchall()}
        if "name" not in cols:
            cur.execute("ALTER TABLE buildings ADD COLUMN name TEXT")
        if "building_type" not in cols:
            cur.execute("ALTER TABLE buildings ADD COLUMN building_type TEXT DEFAULT 'Office'")
        if "has_solar" not in cols:
            cur.execute("ALTER TABLE buildings ADD COLUMN has_solar INTEGER DEFAULT 1")
        if "owner_user_id" not in cols:
            cur.execute("ALTER TABLE buildings ADD COLUMN owner_user_id INTEGER")
        if "connection_type" not in cols:
            cur.execute("ALTER TABLE buildings ADD COLUMN connection_type TEXT DEFAULT 'HT-III'")
        if "sanctioned_kw" not in cols:
            cur.execute("ALTER TABLE buildings ADD COLUMN sanctioned_kw REAL DEFAULT 0.0")
        if "contract_kva" not in cols:
            cur.execute("ALTER TABLE buildings ADD COLUMN contract_kva REAL DEFAULT 0.0")
