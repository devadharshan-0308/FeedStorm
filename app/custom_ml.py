from __future__ import annotations

import io
import numpy as np

from app.db import get_conn
from app.tneb_tariff import hourly_tneb_rate, infer_connection_profile


def _pick_col(df: pd.DataFrame, candidates: list[str]):
    lower_map = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None




def process_uploaded_csv(
    file_bytes: bytes,
    building_name: str,
    building_type: str,
    area_sqm: float,
    tariff_inr: float,
    has_solar: bool,
    owner_user_id: int,
    filename: str = "upload.csv",
) -> dict:
    """Parse an uploaded hourly meter CSV or Excel (.xlsx) file, run the ML chain, and persist to SQLite."""
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

    lower_name = (filename or "").lower()
    if lower_name.endswith((".xlsx", ".xls")) or file_bytes[:2] == b"PK":
        df = pd.read_excel(io.BytesIO(file_bytes))
    else:
        df = pd.read_csv(io.BytesIO(file_bytes))
    if df.empty or len(df) < 48:
        raise ValueError("File must contain at least 48 hourly rows.")

    ts_col = _pick_col(df, ["timestamp", "time", "datetime", "date"])
    kwh_col = _pick_col(df, ["total_energy_kwh", "total_kwh", "kwh", "power", "electricity", "energy_kwh"])
    if not ts_col or not kwh_col:
        raise ValueError("CSV must include a timestamp column (timestamp/time) and an energy column (kwh/total_kwh/power).")

    occ_col = _pick_col(df, ["occupancy_count", "occupancy", "people", "occupants"])
    temp_col = _pick_col(df, ["outdoor_temperature_c", "outdoor_temp_c", "temp", "airtemperature", "temperature"])
    hvac_col = _pick_col(df, ["hvac_energy_kwh", "hvac_kwh", "hvac"])
    light_col = _pick_col(df, ["lighting_energy_kwh", "lighting_kwh", "lighting"])
    plug_col = _pick_col(df, ["plug_load_energy_kwh", "plug_kwh", "plugs"])

    work = pd.DataFrame()
    work["timestamp"] = pd.to_datetime(df[ts_col], errors="coerce")
    work["total_kwh"] = pd.to_numeric(df[kwh_col], errors="coerce")
    work = work.dropna(subset=["timestamp", "total_kwh"]).sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)

    if len(work) < 48:
        raise ValueError("Fewer than 48 valid timestamp/kWh rows remained after parsing.")

    work["hour"] = work["timestamp"].dt.hour
    work["dow"] = work["timestamp"].dt.day_of_week
    work["is_weekend"] = (work["dow"] >= 5).astype(int)
    work["hour_sin"] = np.sin(2 * np.pi * work["hour"] / 24.0)
    work["hour_cos"] = np.cos(2 * np.pi * work["hour"] / 24.0)

    if temp_col:
        work["outdoor_temp_c"] = pd.to_numeric(df.loc[work.index, temp_col], errors="coerce").ffill().bfill().fillna(26.0)
    else:
        work["outdoor_temp_c"] = 24.0 + 6.0 * np.sin(np.pi * (work["hour"] - 6) / 12.0).clip(lower=-0.3)

    if occ_col:
        work["occupancy_count"] = pd.to_numeric(df.loc[work.index, occ_col], errors="coerce").fillna(0).clip(lower=0).astype(int)
    else:
        max_cap = max(20, int(area_sqm / 14.0))
        occ_curve = np.where((work["hour"] >= 8) & (work["hour"] <= 19) & (work["is_weekend"] == 0),
                             np.sin(np.pi * (work["hour"] - 7.5) / 12.5).clip(lower=0.1), 0.0)
        work["occupancy_count"] = np.round(occ_curve * max_cap).astype(int)

    work["hvac_kwh"] = pd.to_numeric(df.loc[work.index, hvac_col], errors="coerce").fillna(work["total_kwh"] * 0.48) if hvac_col else work["total_kwh"] * 0.48
    work["lighting_kwh"] = pd.to_numeric(df.loc[work.index, light_col], errors="coerce").fillna(work["total_kwh"] * 0.09) if light_col else work["total_kwh"] * 0.09
    work["plug_kwh"] = pd.to_numeric(df.loc[work.index, plug_col], errors="coerce").fillna(work["total_kwh"] * 0.43) if plug_col else work["total_kwh"] * 0.43

    work["hvac_on"] = (work["hvac_kwh"] > 0.5).astype(int)
    work["lighting_on"] = (work["lighting_kwh"] > 0.2).astype(int)
    work["hvac_setpoint_c"] = np.where(work["hvac_on"] == 1, 23.5, 27.0)
    work["indoor_temp_c"] = np.where(work["hvac_on"] == 1, 23.8, work["outdoor_temp_c"] * 0.85)
    work["occupancy_rate"] = np.clip(work["occupancy_count"] / max(1.0, area_sqm / 14.0), 0.0, 1.0)
    work["cost_inr"] = np.round(work["total_kwh"] * tariff_inr, 2)


    work["p_lag1"] = work["total_kwh"].shift(1)
    work["p_lag24"] = work["total_kwh"].shift(24)
    work["o_lag1"] = work["occupancy_count"].shift(1)
    work["o_lag24"] = work["occupancy_count"].shift(24)
    work = work.dropna(subset=["p_lag1", "p_lag24", "o_lag1", "o_lag24"]).reset_index(drop=True)

    cut = work["timestamp"].quantile(0.8)
    train = work[work["timestamp"] <= cut]
    test = work[work["timestamp"] > cut]
    if len(test) < 4:
        train = work.iloc[:-8]
        test = work.iloc[-8:]

    occ_feats = ["hour", "hour_sin", "hour_cos", "dow", "is_weekend", "outdoor_temp_c", "o_lag1", "o_lag24"]
    m_occ = HistGradientBoostingRegressor(max_iter=120, max_depth=6, random_state=42).fit(train[occ_feats], train["occupancy_count"])
    work["pred_occupancy"] = np.round(np.clip(m_occ.predict(work[occ_feats]), 0, None), 1)


    eng_feats = ["hour", "hour_sin", "hour_cos", "dow", "is_weekend", "outdoor_temp_c", "pred_occupancy", "hvac_on", "hvac_setpoint_c", "lighting_on", "p_lag1", "p_lag24"]
    m_eng = HistGradientBoostingRegressor(max_iter=150, max_depth=6, random_state=42).fit(train.assign(pred_occupancy=train["occupancy_count"])[eng_feats], train["total_kwh"])
    work["pred_energy_kwh"] = np.round(np.clip(m_eng.predict(work[eng_feats]), 0, None), 2)

    test_pred = np.clip(m_eng.predict(work.loc[test.index, eng_feats]), 0, None)
    mae = round(float(mean_absolute_error(test["total_kwh"], test_pred)), 3)
    rmse = round(float(root_mean_squared_error(test["total_kwh"], test_pred)), 3)
    r2 = round(float(r2_score(test["total_kwh"], test_pred)), 4)


    empty_mask = work["pred_occupancy"] < 2.0
    opt_hvac_on = np.where(empty_mask, 0, work["hvac_on"])
    opt_setpoint = np.where(empty_mask, 28.0, np.maximum(work["hvac_setpoint_c"], 24.0))
    opt_df = work[eng_feats].copy()
    opt_df["hvac_on"] = opt_hvac_on
    opt_df["hvac_setpoint_c"] = opt_setpoint
    raw_opt = np.clip(m_eng.predict(opt_df), 0, None)
    work["opt_hvac_on"] = opt_hvac_on.astype(int)
    work["opt_setpoint_c"] = np.round(opt_setpoint, 1)
    work["opt_energy_kwh"] = np.round(
        np.where(empty_mask & (work["hvac_on"] == 1), np.minimum(raw_opt, np.maximum(0.0, work["pred_energy_kwh"] - work["hvac_kwh"] * 0.75)), np.minimum(raw_opt, work["pred_energy_kwh"])),
        2,
    )

 
    work["residual_kwh"] = np.round(work["total_kwh"] - work["pred_energy_kwh"], 2)
    res_std = max(0.5, float(np.std(work.loc[train.index, "residual_kwh"])))
    zflag = (work["residual_kwh"].abs() > 3.0 * res_std) | ((work["occupancy_count"] == 0) & (work["residual_kwh"] > 2.0 * res_std))
    work["zscore_anomaly"] = zflag.astype(int)

    eui_hr = (work["total_kwh"] / (area_sqm / 100.0)).mean()
    s_eui = round(float(np.clip(25.0 - max(0.0, eui_hr - 2.0) * 4.5, 5.0, 25.0)), 1)
    s_occ = round(float(np.clip(25.0 * (1.0 - ((work["occupancy_count"] == 0) & (work["hvac_on"] == 1)).mean() * 2.5), 5.0, 25.0)), 1)
    s_anom = round(float(np.clip(25.0 * (1.0 - work["zscore_anomaly"].mean() * 8.0), 5.0, 25.0)), 1)
    s_light = round(float(np.clip(25.0 * (1.0 - ((work["occupancy_count"] == 0) & (work["lighting_on"] == 1)).mean() * 2.0), 5.0, 25.0)), 1)
    intel_score = round(s_eui + s_occ + s_anom + s_light, 1)

    peak_kw = float(work["total_kwh"].max())
    if (building_type or "").lower() in ("home", "residential", "house", "apartment"):
        tneb_prof = {"connection_type": "LT-IA", "sanctioned_kw": 0.0, "contract_kva": 0.0}
        effective_tariff = 4.70
    else:
        tneb_prof = infer_connection_profile(area_sqm, peak_kw)
        effective_tariff = 10.45 if tneb_prof["connection_type"] == "LT-V" else 9.40
    conn_type = tneb_prof["connection_type"]
    sanctioned_kw = tneb_prof["sanctioned_kw"]
    contract_kva = tneb_prof["contract_kva"]
    work["cost_inr"] = np.round(
        [k * hourly_tneb_rate(conn_type, int(h), float(work["total_kwh"].sum())) * 1.05 for h, k in zip(work["hour"], work["total_kwh"])],
        2,
    )

    with get_conn() as conn:
        cur = conn.cursor()
        cnt = cur.execute("SELECT COUNT(*) FROM buildings WHERE building_id LIKE 'U%'").fetchone()[0]
        bid = f"U{cnt + 1:03d}"

        cur.execute(
            """INSERT INTO buildings (
                building_id, area_sqm, floors, tariff_inr, intelligence_score,
                score_energy_intensity, score_hvac_alignment, score_anomaly_health,
                score_lighting_efficiency, name, building_type, has_solar, owner_user_id,
                connection_type, sanctioned_kw, contract_kva
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (bid, area_sqm, 3, effective_tariff, intel_score, s_eui, s_occ, s_anom, s_light, building_name, building_type, int(has_solar), owner_user_id, conn_type, sanctioned_kw, contract_kva),
        )

        reading_rows = [
            (
                str(r["timestamp"]),
                bid,
                int(r["hour"]),
                int(r["is_weekend"]),
                "Clear",
                round(float(r["outdoor_temp_c"]), 1),
                58.0,
                round(float(r["indoor_temp_c"]), 1),
                int(r["occupancy_count"]),
                round(float(r["occupancy_rate"]), 3),
                int(r["hvac_on"]),
                float(r["hvac_setpoint_c"]),
                int(r["lighting_on"]),
                round(float(r["hvac_kwh"]), 2),
                round(float(r["lighting_kwh"]), 2),
                round(float(r["plug_kwh"]), 2),
                round(float(r["total_kwh"]), 2),
                float(r["cost_inr"]),
                int(r["zscore_anomaly"]),
                "Residual Z-Score Spike" if r["zscore_anomaly"] else "None",
                "Inspect abnormal load / reduce standby" if r["zscore_anomaly"] else "Normal operation",
            )
            for _, r in work.iterrows()
        ]
        cur.executemany(
            """INSERT INTO hourly_readings (
                timestamp, building_id, hour, is_weekend, weather_condition,
                outdoor_temp_c, outdoor_humidity_pct, indoor_temp_c,
                occupancy_count, occupancy_rate, hvac_on, hvac_setpoint_c, lighting_on,
                hvac_kwh, lighting_kwh, plug_kwh, total_kwh, cost_inr,
                anomaly_label, anomaly_type, recommended_action
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            reading_rows,
        )

        pred_rows = [
            (
                str(r["timestamp"]),
                bid,
                float(r["pred_occupancy"]),
                float(r["pred_energy_kwh"]),
                float(r["opt_energy_kwh"]),
                int(r["opt_hvac_on"]),
                float(r["opt_setpoint_c"]),
                float(r["residual_kwh"]),
                int(r["zscore_anomaly"]),
                int(r["zscore_anomaly"]),
            )
            for _, r in work.iterrows()
        ]
        cur.executemany(
            """INSERT INTO ml_predictions (
                timestamp, building_id, pred_occupancy, pred_energy_kwh,
                opt_energy_kwh, opt_hvac_on, opt_setpoint_c,
                residual_kwh, zscore_anomaly, combined_anomaly
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            pred_rows,
        )

    return {
        "building_id": bid,
        "name": building_name,
        "rows_processed": len(work),
        "intelligence_score": intel_score,
        "anomalies_detected": int(work["zscore_anomaly"].sum()),
        "metrics": {"mae": mae, "rmse": rmse, "r2": r2},
    }
