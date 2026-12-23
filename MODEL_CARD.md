# Model Card — FeedStorm (PS 21)

## 1. Model Overview
FeedStorm uses a **4-stage chained scikit-learn pipeline** (`app/train_models.py`, saved in `app/artifacts/models.joblib`) paired with a Tamil Nadu EB (TNEB) tariff engine (`app/tneb_tariff.py`) and an on-the-fly custom CSV/XLSX pipeline (`app/custom_ml.py`).

| Stage | Task | Algorithm | Key Target |
| :--- | :--- | :--- | :--- |
| **Helper 1** | Occupancy Forecast | `HistGradientBoostingRegressor` | `occupancy_count` |
| **Helper 2** | Chained Energy Forecast | `HistGradientBoostingRegressor` (best of Linear, RF, HistGBR) | `total_energy_kwh` |
| **Helper 3** | HVAC Schedule Optimizer | Rule-based setback / pre-cool + Helper 2 inference | `opt_energy_kwh` |
| **Helper 4** | Anomaly / Waste Detection | 3-sigma Residual Z-score + `IsolationForest` + `RandomForestClassifier` | `zscore_anomaly`, `combined_anomaly` |

## 2. Intended Use & Out-of-Scope Uses
- **Intended Use:** Hourly building energy forecasting, waste/anomaly alerting, HVAC/solar What-If savings estimation, and TNEB (`LT-IA`, `LT-V`, `HT-III`) bill optimization for commercial and office buildings.
- **Out-of-Scope:** Direct autonomous hardware switching of physical HVAC/breaker relays without human-in-the-loop review, or sub-hourly (< 1 hour) power-quality/protection relay decisions.

## 3. Datasets, Sources & Data Quality (EDA)
1. **Primary TNEB Buildings Dataset (`app/data/primary_dataset.xlsx`):**
   - **Scope:** 5 office buildings (`B001`–`B005`, Jan 8 – Mar 31, 2026).
   - **Data Quality:** `10,800` raw hourly rows → `9,960` rows after 168-hour lag window drop; `0` duplicate `(building_id, timestamp)` pairs; `0` missing non-label cells; `2` IQR energy outliers; `1.39%` labeled anomaly rate.
2. **Building Data Genome Project 2 (`app/data/bdg2_office_subset.csv`):**
   - **Source & License:** Open-source [Building Data Genome Project 2 (BDG2)](https://github.com/buds-lab/building-data-genome-project-2) (MIT License), 5 real office buildings (`Robin_office_Gayle`, `Robin_office_Sammie`, `Eagle_office_Mable`, `Shrew_office_Kenneth`, `Lamb_office_Stefani`, 2016–2017).
   - **Data Quality:** `87,730` cleaned meter + weather rows (`86,890` after 168-hour lag drop); weather gaps filled per `site_id` using forward/backward fill.

## 4. Validation Strategy & Quantitative Results
- **Validation Strategy:** Strict **80/20 chronological split** by timestamp (`chronological_split`) with zero future leakage. `StandardScaler` is fit strictly on training data. Helper 2 is evaluated on Helper 1's *predicted* occupancy (`test_chained`).
- **Primary Dataset (9,960 rows):**
  - **Occupancy Forecast:** `MAE = 6.223`, `RMSE = 8.433`, `R² = 0.9445` (beats naive last-week baseline `MAE = 7.985`).
  - **Energy Forecast:**
    - Linear Regression: `MAE = 4.594`, `RMSE = 5.946`, `MAPE = 13.17%`, `R² = 0.9430`
    - Random Forest: `MAE = 2.674`, `RMSE = 3.703`, `MAPE = 5.90%`, `R² = 0.9779`
    - **Gradient Boosting (Selected):** `MAE = 2.611`, `RMSE = 3.584`, `MAPE = 5.99%`, `R² = 0.9793`
  - **Anomaly Detection (Imbalanced `1.39%` positive class):**
    - 3-sigma Residual Z-score: `Precision = 0.429`, `Recall = 0.714`, `F1 = 0.536` (`residual_std = 3.26 kWh`)
    - Isolation Forest: `Precision = 0.130`, `Recall = 0.143`, `F1 = 0.136`
    - Random Forest Classifier: `Precision = 1.000`, `Recall = 0.381`, `F1 = 0.552`
- **BDG2 Real-World Validation (87,730 rows):**
  - **Gradient Boosting (Selected):** `MAE = 1.644`, `RMSE = 3.129`, `MAPE = 6.34%`, `R² = 0.9914`

## 5. Explainability (Global & Local)
- **Global Feature Importance (Permutation Importance on `test_chained`):**
  1. `hvac_on` (`0.7843`)
  2. `building_area_sq_m` (`0.3054`)
  3. `occupancy_count` (`0.0578`)
  4. `outdoor_temperature_c` (`0.0478`)
  5. `rolling_24h_kwh` (`0.0195`)
  6. `lighting_on` (`0.0169`)
  7. `hour_cos` (`0.0166`)
  8. `p_lag168` (`0.0092`)
- **Local Explanations:** Every anomaly row stores `residual_kwh = actual - predicted` alongside `anomaly_type` and `recommended_action`, and `gemini_mcp.py` translates live alerts into plain-English explanations.

## 6. Fairness, Privacy & Limitations
- **Privacy:** No personally identifiable information (PII) is used in ML training; occupancy is aggregate headcount only. User auth (`auth.py`) hashes passwords with PBKDF2-HMAC-SHA256.
- **Limitations:** Custom CSV uploads (`custom_ml.py`) without occupancy or sub-meter columns rely on heuristic splits (`48%` HVAC / `9%` lighting) and require at least `48` hourly rows. TNEB rates in `tneb_tariff.py` reflect configured tariff slabs and should be updated if TANGEDCO/TNPDCL revises tariffs.
