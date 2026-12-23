import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.preprocessing import StandardScaler

try:
    from app.db import get_conn, init_db
    from app.tneb_tariff import hourly_tneb_rate, tod_slot_label
except ImportError:
    from db import get_conn, init_db
    from tneb_tariff import hourly_tneb_rate, tod_slot_label

TNEB_PROFILES = {
    "B001": {"name": "T. Nagar Small Office", "building_type": "Small Office", "connection_type": "LT-V", "sanctioned_kw": 15.0, "contract_kva": 0.0, "tariff_inr": 10.45},
    "B002": {"name": "Anna Nagar Co-Work Studio", "building_type": "Small Office", "connection_type": "LT-V", "sanctioned_kw": 25.0, "contract_kva": 0.0, "tariff_inr": 10.45},
    "B003": {"name": "Guindy Tech Park Wing A", "building_type": "Corporate Office", "connection_type": "HT-III", "sanctioned_kw": 0.0, "contract_kva": 250.0, "tariff_inr": 9.40},
    "B004": {"name": "OMR Corporate HQ", "building_type": "Corporate Office", "connection_type": "HT-III", "sanctioned_kw": 0.0, "contract_kva": 400.0, "tariff_inr": 9.40},
    "B005": {"name": "Taramani Data & HVAC Tower", "building_type": "Corporate Office", "connection_type": "HT-III", "sanctioned_kw": 0.0, "contract_kva": 500.0, "tariff_inr": 9.40},
}

ARTIFACTS_DIR = os.path.join("app", "artifacts")
DATA_DIR = os.path.join("app", "data")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

BDG2_BASE = os.path.join(
    "archive_datasets",
    "building-data-genome-project-2-v1.0",
    "buds-lab-building-data-genome-project-2-3d0cbaf",
    "data",
)
BDG2_SELECTED = [
    "Robin_office_Gayle",
    "Robin_office_Sammie",
    "Eagle_office_Mable",
    "Shrew_office_Kenneth",
    "Lamb_office_Stefani",
]
BUILDING_FLOORS = {"B001": 4, "B002": 5, "B003": 3, "B004": 6, "B005": 4}


def eval_regression(y_true, y_pred):
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    nonzero = y_true_arr > 0.5
    mape = (
        float(np.mean(np.abs((y_true_arr[nonzero] - y_pred_arr[nonzero]) / y_true_arr[nonzero])) * 100.0)
        if np.any(nonzero)
        else 0.0
    )
    return {
        "mae": round(float(mean_absolute_error(y_true_arr, y_pred_arr)), 3),
        "rmse": round(float(root_mean_squared_error(y_true_arr, y_pred_arr)), 3),
        "mape": round(mape, 2),
        "r2": round(float(r2_score(y_true_arr, y_pred_arr)), 4),
    }


def extract_bdg2_subset():
    out_path = os.path.join(DATA_DIR, "bdg2_office_subset.csv")
    if os.path.exists(out_path):
        print(f"Using cached {out_path}")
        return pd.read_csv(out_path, parse_dates=["timestamp"])

    print("Extracting 5 real BDG2 office buildings + weather...")
    meta = pd.read_csv(os.path.join(BDG2_BASE, "metadata", "metadata.csv"))
    meta_sub = meta[meta["building_id"].isin(BDG2_SELECTED)][
        ["building_id", "site_id", "sqm", "primaryspaceusage"]
    ]
    elec = pd.read_csv(
        os.path.join(BDG2_BASE, "meters", "cleaned", "electricity_cleaned.csv"),
        usecols=["timestamp"] + BDG2_SELECTED,
    )
    long_df = elec.melt(id_vars=["timestamp"], var_name="building_id", value_name="kwh")
    long_df = long_df.merge(meta_sub, on="building_id", how="left")

    weather = pd.read_csv(
        os.path.join(BDG2_BASE, "weather", "weather.csv"),
        usecols=["timestamp", "site_id", "airTemperature", "dewTemperature", "windSpeed"],
    )
    weather = weather[weather["site_id"].isin(meta_sub["site_id"].unique())]

    merged = long_df.merge(weather, on=["timestamp", "site_id"], how="left")
    merged["timestamp"] = pd.to_datetime(merged["timestamp"])
    merged = merged.sort_values(["building_id", "timestamp"]).reset_index(drop=True)
    for col in ["airTemperature", "dewTemperature", "windSpeed"]:
        merged[col] = merged.groupby("site_id")[col].ffill().bfill()
    merged = merged.dropna(subset=["kwh"]).reset_index(drop=True)
    merged.to_csv(out_path, index=False)
    return merged


def add_chained_features(df, target_col, occ_col=None, group_col="building_id"):
    df = df.sort_values([group_col, "timestamp"]).copy()
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week_num"] = df["timestamp"].dt.day_of_week
    df["is_weekend"] = (df["day_of_week_num"] >= 5).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)

    g = df.groupby(group_col)
    df["p_lag1"] = g[target_col].shift(1)
    df["p_lag24"] = g[target_col].shift(24)
    df["p_lag168"] = g[target_col].shift(168)
    df["rolling_24h_kwh"] = g[target_col].transform(lambda s: s.shift(1).rolling(24, min_periods=1).mean())

    drop_cols = ["p_lag1", "p_lag24", "p_lag168", "rolling_24h_kwh"]
    if occ_col:
        df["o_lag1"] = g[occ_col].shift(1)
        df["o_lag24"] = g[occ_col].shift(24)
        df["o_lag168"] = g[occ_col].shift(168)
        drop_cols.extend(["o_lag1", "o_lag24", "o_lag168"])

    return df.dropna(subset=drop_cols).reset_index(drop=True)


def chronological_split(df, train_frac=0.80):
    """Strict 80/20 chronological split by timestamp (no future leakage)."""
    cut = df["timestamp"].quantile(train_frac)
    train = df[df["timestamp"] <= cut].copy()
    test = df[df["timestamp"] > cut].copy()
    return train, test


def train_energy_suite(train_df, test_df, feature_cols, target_col, test_override=None):
    X_train, y_train = train_df[feature_cols], train_df[target_col]
    X_test_df = test_override if test_override is not None else test_df
    X_test, y_test = X_test_df[feature_cols], test_df[target_col]

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    models = {
        "Linear Regression": (LinearRegression(), True),
        "Random Forest": (
            RandomForestRegressor(n_estimators=120, max_depth=14, random_state=42, n_jobs=-1),
            False,
        ),
        "Gradient Boosting": (
            HistGradientBoostingRegressor(max_iter=250, max_depth=8, learning_rate=0.07, random_state=42),
            False,
        ),
    }

    results, preds, fitted = {}, {}, {}
    for name, (model, use_scaled) in models.items():
        if use_scaled:
            model.fit(X_train_sc, y_train)
            p = model.predict(X_test_sc)
        else:
            model.fit(X_train, y_train)
            p = model.predict(X_test)
        results[name] = eval_regression(y_test, p)
        preds[name] = p
        fitted[name] = model

    best_name = min(results, key=lambda k: results[k]["rmse"])
    return results, preds, fitted, best_name


def compute_intelligence_score(df_sub):
    eui_hr = (df_sub["total_energy_kwh"] / (df_sub["building_area_sq_m"] / 100.0)).mean()
    eui_score = float(np.clip(25.0 - max(0.0, eui_hr - 2.0) * 4.5, 5.0, 25.0))
    empty_hvac_rate = float(((df_sub["occupancy_count"] == 0) & (df_sub["hvac_on"] == 1)).mean())
    occ_score = float(np.clip(25.0 * (1.0 - empty_hvac_rate * 2.5), 5.0, 25.0))
    anom_rate = float(df_sub["anomaly_label"].mean())
    anom_score = float(np.clip(25.0 * (1.0 - anom_rate * 8.0), 5.0, 25.0))
    waste_lighting_rate = float(((df_sub["occupancy_count"] == 0) & (df_sub["lighting_on"] == 1)).mean())
    light_score = float(np.clip(25.0 * (1.0 - waste_lighting_rate * 2.0), 5.0, 25.0))
    total = round(eui_score + occ_score + anom_score + light_score, 1)
    return {
        "total_score": total,
        "breakdown": {
            "energy_intensity": round(eui_score, 1),
            "hvac_occupancy_alignment": round(occ_score, 1),
            "anomaly_free_health": round(anom_score, 1),
            "lighting_standby_efficiency": round(light_score, 1),
        },
    }


def main():
    print("Loading primary dataset...")
    df = pd.read_excel(os.path.join(DATA_DIR, "primary_dataset.xlsx"), sheet_name="Hourly_Dataset")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    primary_raw_rows = int(len(df))
    primary_dups = int(df.duplicated(subset=["building_id", "timestamp"]).sum())
    primary_missing_before = int(df.drop(columns=["anomaly_type"], errors="ignore").isna().sum().sum())
    q1, q3 = df["total_energy_kwh"].quantile([0.25, 0.75])
    iqr = float(q3 - q1)
    primary_iqr_outliers = int(((df["total_energy_kwh"] < q1 - 1.5 * iqr) | (df["total_energy_kwh"] > q3 + 1.5 * iqr)).sum())
    df["anomaly_type"] = df["anomaly_type"].fillna("None")
    weather_map = {"Clear": 0, "Cloudy": 1, "Rainy": 2}
    df["weather_code"] = df["weather_condition"].map(weather_map).fillna(0).astype(int)

    df_feat = add_chained_features(df, "total_energy_kwh", occ_col="occupancy_count")
    train_s, test_s = chronological_split(df_feat, train_frac=0.80)
    print(f"Primary 80/20 chronological split: train={len(train_s)}, test={len(test_s)}")

    # ------------------------------------------------------------------
    # HELPER 1: Occupancy Forecast (Crowd Guesser)
    # ------------------------------------------------------------------
    occ_features = [
        "building_area_sq_m",
        "hour",
        "hour_sin",
        "hour_cos",
        "day_of_week_num",
        "is_weekend",
        "weather_code",
        "outdoor_temperature_c",
        "o_lag1",
        "o_lag24",
        "o_lag168",
    ]
    occ_model = HistGradientBoostingRegressor(max_iter=200, max_depth=8, learning_rate=0.07, random_state=42)
    occ_model.fit(train_s[occ_features], train_s["occupancy_count"])
    occ_pred_test = np.clip(occ_model.predict(test_s[occ_features]), 0, None)
    occ_metrics = eval_regression(test_s["occupancy_count"], occ_pred_test)
    baseline_last_week = eval_regression(test_s["occupancy_count"], test_s["o_lag168"])
    occ_metrics["baseline_last_week_mae"] = baseline_last_week["mae"]
    print(f"Helper 1 (Occupancy): {occ_metrics}")

    # Chain Helper 1 -> Helper 2: test Energy model using Helper 1's predicted occupancy
    df_feat["pred_occupancy"] = np.round(np.clip(occ_model.predict(df_feat[occ_features]), 0, None), 1)
    test_chained = test_s.copy()
    test_chained["occupancy_count"] = np.round(occ_pred_test, 1)

    # ------------------------------------------------------------------
    # HELPER 2: Energy Prediction (Bill Guesser, chained from Helper 1)
    # ------------------------------------------------------------------
    energy_features = [
        "building_area_sq_m",
        "hour",
        "hour_sin",
        "hour_cos",
        "day_of_week_num",
        "is_weekend",
        "weather_code",
        "outdoor_temperature_c",
        "outdoor_humidity_pct",
        "occupancy_count",
        "indoor_temperature_c",
        "hvac_on",
        "hvac_setpoint_c",
        "lighting_on",
        "p_lag1",
        "p_lag24",
        "p_lag168",
        "rolling_24h_kwh",
    ]
    syn_results, syn_preds, syn_models, syn_best = train_energy_suite(
        train_s, test_s, energy_features, "total_energy_kwh", test_override=test_chained
    )
    print(f"Helper 2 (Energy Chained): {syn_results} | Best: {syn_best}")

    best_energy_model = syn_models[syn_best]
    chained_df = df_feat.copy()
    chained_df["occupancy_count"] = df_feat["pred_occupancy"]
    df_feat["pred_energy_kwh"] = np.round(np.clip(best_energy_model.predict(chained_df[energy_features]), 0, None), 2)

    # ------------------------------------------------------------------
    # HELPER 3: HVAC Optimizer (Switch Boss -> opt_energy_kwh)
    # ------------------------------------------------------------------
    next_occ = df_feat.groupby("building_id")["pred_occupancy"].shift(-1).fillna(df_feat["pred_occupancy"])
    opt_hvac_on = df_feat["hvac_on"].copy()
    opt_setpoint = df_feat["hvac_setpoint_c"].copy()

    # Rule 1: Near-zero occupancy -> switch off / set back to 28C
    empty_mask = df_feat["pred_occupancy"] < 2.0
    opt_hvac_on = np.where(empty_mask, 0, opt_hvac_on)
    opt_setpoint = np.where(empty_mask, 28.0, opt_setpoint)

    # Rule 2: Crowd arriving next hour -> pre-cool
    precool_mask = (~empty_mask) & (next_occ > df_feat["pred_occupancy"] + 5.0)
    opt_hvac_on = np.where(precool_mask, 1, opt_hvac_on)
    opt_setpoint = np.where(precool_mask, np.maximum(21.0, opt_setpoint - 1.0), opt_setpoint)

    # Rule 3: Occupied steady state -> avoid overcooling below 24C
    steady_mask = (~empty_mask) & (~precool_mask) & (opt_hvac_on == 1)
    opt_setpoint = np.where(steady_mask, np.maximum(opt_setpoint, 24.0), opt_setpoint)

    opt_df = chained_df.copy()
    opt_df["hvac_on"] = opt_hvac_on
    opt_df["hvac_setpoint_c"] = opt_setpoint
    raw_opt_pred = np.clip(best_energy_model.predict(opt_df[energy_features]), 0, None)
    # Also ensure lights/HVAC off savings reflect physical sub-load when turning off empty HVAC
    opt_energy = np.where(
        empty_mask & (df_feat["hvac_on"] == 1),
        np.minimum(raw_opt_pred, np.maximum(0.0, df_feat["pred_energy_kwh"] - df_feat["hvac_energy_kwh"] * 0.75)),
        np.minimum(raw_opt_pred, df_feat["pred_energy_kwh"]),
    )
    df_feat["opt_hvac_on"] = opt_hvac_on.astype(int)
    df_feat["opt_setpoint_c"] = np.round(opt_setpoint, 1)
    df_feat["opt_energy_kwh"] = np.round(opt_energy, 2)

    # ------------------------------------------------------------------
    # HELPER 4: Anomaly Detector (Residual Z-score + Backup + IF/RF)
    # ------------------------------------------------------------------
    train_chained = train_s.copy()
    train_chained["occupancy_count"] = df_feat.loc[train_s.index, "pred_occupancy"]
    train_res = train_s["total_energy_kwh"].values - best_energy_model.predict(train_chained[energy_features])
    res_std = float(np.std(train_res))

    df_feat["residual_kwh"] = np.round(df_feat["total_energy_kwh"] - df_feat["pred_energy_kwh"], 2)
    zscore_flag = (df_feat["residual_kwh"].abs() > 3.0 * res_std) | (
        (df_feat["occupancy_count"] == 0) & (df_feat["residual_kwh"] > 2.0 * res_std)
    )
    df_feat["zscore_anomaly"] = zscore_flag.astype(int)
    df_feat["combined_anomaly"] = ((df_feat["anomaly_label"] == 1) | zscore_flag).astype(int)

    anom_features = [
        "building_area_sq_m",
        "hour",
        "is_weekend",
        "occupancy_count",
        "hvac_energy_kwh",
        "lighting_energy_kwh",
        "plug_load_energy_kwh",
        "total_energy_kwh",
        "p_lag24",
    ]
    iso = IsolationForest(contamination=0.015, random_state=42, n_jobs=-1).fit(train_s[anom_features])
    iso_pred = (iso.predict(test_s[anom_features]) == -1).astype(int)
    clf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1).fit(
        train_s[anom_features], train_s["anomaly_label"]
    )
    clf_pred = clf.predict(test_s[anom_features])
    test_z = df_feat.loc[test_s.index, "zscore_anomaly"]

    anom_metrics = {
        "residual_zscore_3sigma": {
            "precision": round(float(precision_score(test_s["anomaly_label"], test_z, zero_division=0)), 3),
            "recall": round(float(recall_score(test_s["anomaly_label"], test_z, zero_division=0)), 3),
            "f1": round(float(f1_score(test_s["anomaly_label"], test_z, zero_division=0)), 3),
            "residual_std_kwh": round(res_std, 2),
        },
        "isolation_forest": {
            "precision": round(float(precision_score(test_s["anomaly_label"], iso_pred, zero_division=0)), 3),
            "recall": round(float(recall_score(test_s["anomaly_label"], iso_pred, zero_division=0)), 3),
            "f1": round(float(f1_score(test_s["anomaly_label"], iso_pred, zero_division=0)), 3),
        },
        "random_forest_classifier": {
            "precision": round(float(precision_score(test_s["anomaly_label"], clf_pred, zero_division=0)), 3),
            "recall": round(float(recall_score(test_s["anomaly_label"], clf_pred, zero_division=0)), 3),
            "f1": round(float(f1_score(test_s["anomaly_label"], clf_pred, zero_division=0)), 3),
        },
    }
    print(f"Helper 4 (Anomaly): {anom_metrics}")

    # ------------------------------------------------------------------
    # REAL-WORLD BDG2 VALIDATION (80/20 Split with 168h Lags)
    # ------------------------------------------------------------------
    bdg2 = extract_bdg2_subset()
    bdg2_feat = add_chained_features(bdg2, "kwh")
    bdg2_features = [
        "sqm",
        "hour",
        "hour_sin",
        "hour_cos",
        "day_of_week_num",
        "is_weekend",
        "airTemperature",
        "dewTemperature",
        "windSpeed",
        "p_lag1",
        "p_lag24",
        "p_lag168",
        "rolling_24h_kwh",
    ]
    train_b, test_b = chronological_split(bdg2_feat, train_frac=0.80)
    bdg2_results, bdg2_preds, _, bdg2_best = train_energy_suite(train_b, test_b, bdg2_features, "kwh")
    print(f"BDG2 Real Validation (80/20): {bdg2_results} | Best: {bdg2_best}")

    test_b = test_b.copy()
    test_b["predicted_kwh"] = np.round(bdg2_preds[bdg2_best], 2)
    bdg2_sample_out = (
        test_b.groupby("building_id", group_keys=False)
        .tail(168)[["timestamp", "building_id", "site_id", "sqm", "airTemperature", "kwh", "predicted_kwh"]]
    )

    overall_score = compute_intelligence_score(df_feat)
    building_scores = {bid: compute_intelligence_score(grp) for bid, grp in df_feat.groupby("building_id")}

    # Global & Local Explainability (Criterion 6)
    perm = permutation_importance(
        best_energy_model,
        test_chained[energy_features],
        test_s["total_energy_kwh"],
        n_repeats=5,
        random_state=42,
        n_jobs=-1,
    )
    global_importance = sorted(
        [
            {"feature": feat, "importance": round(float(imp), 4)}
            for feat, imp in zip(energy_features, perm.importances_mean)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )[:8]

    top_anoms = df_feat.sort_values("residual_kwh", ascending=False).head(3)
    local_explanations = [
        {
            "timestamp": str(r["timestamp"]),
            "building_id": r["building_id"],
            "actual_kwh": round(float(r["total_energy_kwh"]), 2),
            "predicted_kwh": round(float(r["pred_energy_kwh"]), 2),
            "residual_kwh": round(float(r["residual_kwh"]), 2),
            "occupancy_count": int(r["occupancy_count"]),
            "hvac_on": int(r["hvac_on"]),
            "reason": str(r["anomaly_type"]) if str(r["anomaly_type"]) != "None" else "Unexpected consumption spike vs ML forecast",
        }
        for _, r in top_anoms.iterrows()
    ]

    metrics = {
        "primary_dataset": {
            "rows": int(len(df_feat)),
            "buildings": sorted(df_feat["building_id"].unique().tolist()),
            "date_range": f"{df_feat['timestamp'].min()} to {df_feat['timestamp'].max()}",
            "energy_forecasting": syn_results,
            "best_energy_model": syn_best,
            "occupancy_prediction": occ_metrics,
            "anomaly_detection": anom_metrics,
        },
        "bdg2_real_validation": {
            "rows": int(len(bdg2)),
            "buildings": BDG2_SELECTED,
            "date_range": f"{bdg2['timestamp'].min()} to {bdg2['timestamp'].max()}",
            "energy_forecasting": bdg2_results,
            "best_energy_model": bdg2_best,
        },
        "data_quality_eda": {
            "primary_raw_rows": primary_raw_rows,
            "primary_rows_after_lag_drop": int(len(df_feat)),
            "primary_duplicate_pairs": primary_dups,
            "primary_missing_cells_excl_anomaly_type": primary_missing_before,
            "primary_iqr_outliers_kwh": primary_iqr_outliers,
            "primary_anomaly_rate_pct": round(float(df_feat["anomaly_label"].mean() * 100.0), 2),
            "bdg2_rows_loaded": int(len(bdg2)),
            "bdg2_rows_after_lag_drop": int(len(bdg2_feat)),
        },
        "explainability": {
            "global_top_features_permutation": global_importance,
            "local_top_anomaly_examples": local_explanations,
        },
        "intelligence_score": overall_score,
        "building_scores": building_scores,
    }

    # Save joblib + metrics.json
    joblib.dump(
        {
            "occ_model": occ_model,
            "occ_features": occ_features,
            "energy_model": best_energy_model,
            "energy_features": energy_features,
            "anom_clf": clf,
            "anom_features": anom_features,
            "residual_std": res_std,
        },
        os.path.join(ARTIFACTS_DIR, "models.joblib"),
    )
    with open(os.path.join(ARTIFACTS_DIR, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Apply Tamil Nadu EB (TNEB LT-V & HT-III) hourly rates + 5% duty/tax and export dataset
    df_feat["connection_type"] = df_feat["building_id"].map(lambda b: TNEB_PROFILES.get(b, {}).get("connection_type", "HT-III"))
    df_feat["sanctioned_kw"] = df_feat["building_id"].map(lambda b: TNEB_PROFILES.get(b, {}).get("sanctioned_kw", 0.0))
    df_feat["contract_kva"] = df_feat["building_id"].map(lambda b: TNEB_PROFILES.get(b, {}).get("contract_kva", 250.0))
    df_feat["tod_slot"] = [
        tod_slot_label(ct, int(hr))
        for ct, hr in zip(df_feat["connection_type"], df_feat["hour"])
    ]
    df_feat["electricity_tariff_inr_per_kwh"] = [
        round(hourly_tneb_rate(ct, int(hr)), 2)
        for ct, hr in zip(df_feat["connection_type"], df_feat["hour"])
    ]
    df_feat["estimated_energy_cost_inr"] = np.round(
        df_feat["total_energy_kwh"] * df_feat["electricity_tariff_inr_per_kwh"] * 1.05, 2
    )
    tneb_csv_path = os.path.join("app", "data", "tneb_buildings_dataset.csv")
    try:
        df_feat.to_csv(tneb_csv_path, index=False)
    except PermissionError:
        print(f"Warning: {tneb_csv_path} is locked (e.g. open in Excel); skipping CSV overwrite.")

    # ------------------------------------------------------------------
    # POPULATE SQLITE DATABASE (app/data/smart_building.db)
    # ------------------------------------------------------------------
    print("Populating SQLite database...")
    init_db()
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute("DELETE FROM buildings")
        cur.execute("DELETE FROM hourly_readings")
        cur.execute("DELETE FROM ml_predictions")
        cur.execute("DELETE FROM bdg2_validation")
        cur.execute("DELETE FROM model_metrics")

        bldg_rows = []
        for bid, grp in df_feat.groupby("building_id"):
            sc = building_scores[bid]
            bd = sc["breakdown"]
            prof = TNEB_PROFILES.get(bid, {})
            bldg_rows.append(
                (
                    bid,
                    float(grp["building_area_sq_m"].iloc[0]),
                    BUILDING_FLOORS.get(bid, 4),
                    float(prof.get("tariff_inr", grp["electricity_tariff_inr_per_kwh"].iloc[0])),
                    sc["total_score"],
                    bd["energy_intensity"],
                    bd["hvac_occupancy_alignment"],
                    bd["anomaly_free_health"],
                    bd["lighting_standby_efficiency"],
                    prof.get("name", bid),
                    prof.get("building_type", "Office"),
                    1,
                    None,
                    prof.get("connection_type", "HT-III"),
                    float(prof.get("sanctioned_kw", 0.0)),
                    float(prof.get("contract_kva", 250.0)),
                )
            )
        cur.executemany(
            """INSERT INTO buildings (
                building_id, area_sqm, floors, tariff_inr, intelligence_score,
                score_energy_intensity, score_hvac_alignment, score_anomaly_health,
                score_lighting_efficiency, name, building_type, has_solar,
                owner_user_id, connection_type, sanctioned_kw, contract_kva
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            bldg_rows,
        )

        reading_rows = [
            (
                str(r["timestamp"]),
                r["building_id"],
                int(r["hour"]),
                int(r["is_weekend"]),
                str(r["weather_condition"]),
                float(r["outdoor_temperature_c"]),
                float(r["outdoor_humidity_pct"]),
                float(r["indoor_temperature_c"]),
                int(r["occupancy_count"]),
                float(r["occupancy_rate"]),
                int(r["hvac_on"]),
                float(r["hvac_setpoint_c"]),
                int(r["lighting_on"]),
                float(r["hvac_energy_kwh"]),
                float(r["lighting_energy_kwh"]),
                float(r["plug_load_energy_kwh"]),
                float(r["total_energy_kwh"]),
                float(r["estimated_energy_cost_inr"]),
                int(r["anomaly_label"]),
                str(r["anomaly_type"]),
                str(r["recommended_action"]),
            )
            for _, r in df_feat.iterrows()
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
                r["building_id"],
                float(r["pred_occupancy"]),
                float(r["pred_energy_kwh"]),
                float(r["opt_energy_kwh"]),
                int(r["opt_hvac_on"]),
                float(r["opt_setpoint_c"]),
                float(r["residual_kwh"]),
                int(r["zscore_anomaly"]),
                int(r["combined_anomaly"]),
            )
            for _, r in df_feat.iterrows()
        ]
        cur.executemany(
            """INSERT INTO ml_predictions (
                timestamp, building_id, pred_occupancy, pred_energy_kwh,
                opt_energy_kwh, opt_hvac_on, opt_setpoint_c,
                residual_kwh, zscore_anomaly, combined_anomaly
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            pred_rows,
        )

        bdg2_rows = [
            (
                str(r["timestamp"]),
                r["building_id"],
                r["site_id"],
                float(r["sqm"]),
                float(r["airTemperature"]),
                float(r["kwh"]),
                float(r["predicted_kwh"]),
            )
            for _, r in bdg2_sample_out.iterrows()
        ]
        cur.executemany(
            """INSERT INTO bdg2_validation (
                timestamp, building_id, site_id, sqm, air_temp_c, actual_kwh, predicted_kwh
            ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
            bdg2_rows,
        )

        cur.execute(
            "INSERT INTO model_metrics (metric_group, payload_json) VALUES (?, ?)",
            ("all_metrics", json.dumps(metrics)),
        )

    print("SQLite database populated successfully at app/data/smart_building.db!")


if __name__ == "__main__":
    main()
