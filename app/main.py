import csv
import io
import json
import os
from datetime import datetime, timezone
from typing import List, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.sessions import SessionMiddleware

from app.auth import (
    BASE_URL,
    SESSION_SECRET,
    clear_session_cookie,
    get_current_user,
    hash_password,
    oauth,
    oauth_status,
    set_session_cookie,
    upsert_oauth_user,
    verify_password,
)
from app.custom_ml import process_uploaded_csv
from app.db import DB_PATH, get_conn, init_db

STATIC_DIR = os.path.join("app", "static")

app = FastAPI(title="FeedStorm - Smart Building Energy Optimization", version="3.0.0")
app.add_middleware(SessionMiddleware, secret_key=SESSION_SECRET)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.on_event("startup")
def startup_event():
    init_db()


def ensure_db():
    if not os.path.exists(DB_PATH):
        raise RuntimeError("SQLite database not found. Run app/train_models.py first.")


# ------------------------------------------------------------------
# Pydantic Schemas
# ------------------------------------------------------------------
class RegisterRequest(BaseModel):
    email: str
    name: str
    password: str = Field(min_length=4)


class LoginRequest(BaseModel):
    email: str
    password: str


class DemoLoginRequest(BaseModel):
    role: str = "user"


class TrackingRequestCreate(BaseModel):
    org_name: str = Field(min_length=2)
    contact_name: str = Field(min_length=2)
    email: str = Field(min_length=3)
    building_type: str = "Office"
    area_sqm: float = Field(default=1500.0, gt=10)
    monthly_bill_inr: float = Field(default=80000.0, ge=0)
    has_solar: bool = False
    goals: List[str] = Field(default_factory=lambda: ["Energy Consumption", "Anomaly Alerts"])
    notes: str = ""


class TrackingStatusUpdate(BaseModel):
    status: str


class SimulationRequest(BaseModel):
    building_id: str = "B001"
    setpoint_delta_c: float = Field(default=1.5, ge=-2.0, le=5.0)
    empty_lighting_off: bool = True
    empty_hvac_standby: bool = True
    solar_offset_pct: float = Field(default=20.0, ge=0.0, le=60.0)
    emission_factor_kg_per_kwh: float = Field(default=0.716, ge=0.1, le=1.5)
    save: bool = True


# ------------------------------------------------------------------
# Page Routes
# ------------------------------------------------------------------
@app.get("/")
def read_landing():
    return FileResponse(os.path.join(STATIC_DIR, "landing.html"))


@app.get("/twin")
def read_twin():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


# ------------------------------------------------------------------
# Auth & OAuth Endpoints
# ------------------------------------------------------------------
@app.get("/api/auth/me")
def api_auth_me(request: Request):
    user = get_current_user(request)
    return {"user": user, "oauth": oauth_status()}


@app.post("/api/auth/register")
def api_auth_register(req: RegisterRequest):
    email_clean = req.email.strip().lower()
    if "@" not in email_clean:
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")
    with get_conn() as conn:
        cur = conn.cursor()
        exists = cur.execute("SELECT 1 FROM users WHERE email = ?", (email_clean,)).fetchone()
        if exists:
            raise HTTPException(status_code=409, detail="An account with this email already exists.")
        total = cur.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        role = "admin" if total == 0 else "user"
        now = datetime.now(timezone.utc).isoformat()
        cur.execute(
            "INSERT INTO users (email, name, provider, password_hash, role, created_at) VALUES (?, ?, 'local', ?, ?, ?)",
            (email_clean, req.name.strip(), hash_password(req.password), role, now),
        )
        uid = cur.lastrowid
        user = dict(
            cur.execute("SELECT id, email, name, provider, role, created_at FROM users WHERE id = ?", (uid,)).fetchone()
        )
    resp = JSONResponse({"user": user})
    set_session_cookie(resp, user)
    return resp


@app.post("/api/auth/login")
def api_auth_login(req: LoginRequest):
    email_clean = req.email.strip().lower()
    with get_conn() as conn:
        row = conn.execute(
            "SELECT id, email, name, provider, password_hash, role, created_at FROM users WHERE email = ?",
            (email_clean,),
        ).fetchone()
    if not row or not verify_password(req.password, row["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    user = {k: row[k] for k in ("id", "email", "name", "provider", "role", "created_at")}
    resp = JSONResponse({"user": user})
    set_session_cookie(resp, user)
    return resp


@app.post("/api/auth/demo")
def api_auth_demo(req: DemoLoginRequest):
    is_admin = req.role == "admin"
    email = "admin@feedstorm.local" if is_admin else "demo@feedstorm.local"
    name = "FeedStorm Admin" if is_admin else "Demo Facility Manager"
    user = upsert_oauth_user(email=email, name=name, provider="demo", force_role="admin" if is_admin else "user")
    resp = JSONResponse({"user": user})
    set_session_cookie(resp, user)
    return resp


@app.post("/api/auth/logout")
def api_auth_logout():
    resp = JSONResponse({"ok": True})
    clear_session_cookie(resp)
    return resp


@app.get("/auth/github")
async def auth_github(request: Request):
    if not oauth_status()["github_configured"]:
        raise HTTPException(status_code=400, detail="GITHUB_CLIENT_ID / GITHUB_CLIENT_SECRET not configured in .env")
    redirect_uri = f"{BASE_URL}/auth/github/callback"
    return await oauth.github.authorize_redirect(request, redirect_uri)


@app.get("/auth/github/callback")
async def auth_github_callback(request: Request):
    if not oauth_status()["github_configured"]:
        return RedirectResponse("/?auth_error=github_not_configured")
    token = await oauth.github.authorize_access_token(request)
    profile_resp = await oauth.github.get("user", token=token)
    profile = profile_resp.json()
    email = profile.get("email")
    if not email:
        emails_resp = await oauth.github.get("user/emails", token=token)
        emails = emails_resp.json()
        primary = next((e for e in emails if e.get("primary")), emails[0] if emails else None)
        email = primary["email"] if primary else f"{profile.get('login', 'github')}@users.noreply.github.com"
    user = upsert_oauth_user(email=email, name=profile.get("name") or profile.get("login") or "GitHub User", provider="github")
    resp = RedirectResponse("/#workspace")
    set_session_cookie(resp, user)
    return resp


@app.get("/auth/google")
async def auth_google(request: Request):
    if not oauth_status()["google_configured"]:
        raise HTTPException(status_code=400, detail="GOOGLE_CLIENT_ID / GOOGLE_CLIENT_SECRET not configured in .env")
    redirect_uri = f"{BASE_URL}/auth/google/callback"
    return await oauth.google.authorize_redirect(request, redirect_uri)


@app.get("/auth/google/callback")
async def auth_google_callback(request: Request):
    if not oauth_status()["google_configured"]:
        return RedirectResponse("/?auth_error=google_not_configured")
    token = await oauth.google.authorize_access_token(request)
    userinfo = token.get("userinfo")
    if not userinfo:
        resp_info = await oauth.google.get("https://openidconnect.googleapis.com/v1/userinfo", token=token)
        userinfo = resp_info.json()
    email = userinfo.get("email")
    if not email:
        return RedirectResponse("/?auth_error=no_email")
    user = upsert_oauth_user(email=email, name=userinfo.get("name") or email.split("@")[0], provider="google")
    resp = RedirectResponse("/#workspace")
    set_session_cookie(resp, user)
    return resp


# ------------------------------------------------------------------
# Energy Tracking Requests & Custom CSV Upload
# ------------------------------------------------------------------
@app.post("/api/requests")
def api_create_request(req: TrackingRequestCreate, request: Request):
    user = get_current_user(request)
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute(
            """INSERT INTO tracking_requests (
                user_id, org_name, contact_name, email, building_type,
                area_sqm, monthly_bill_inr, has_solar, goals_json, notes, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)""",
            (
                user["id"] if user else None,
                req.org_name.strip(),
                req.contact_name.strip(),
                req.email.strip().lower(),
                req.building_type,
                req.area_sqm,
                req.monthly_bill_inr,
                int(req.has_solar),
                json.dumps(req.goals),
                req.notes.strip(),
                now,
            ),
        )
        rid = cur.lastrowid
    return {"id": rid, "status": "pending", "message": "Tracking request submitted!"}


@app.get("/api/requests")
def api_list_requests(request: Request):
    user = get_current_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="Sign in to view tracking requests.")
    with get_conn() as conn:
        if user["role"] == "admin":
            rows = conn.execute("SELECT * FROM tracking_requests ORDER BY id DESC").fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM tracking_requests WHERE user_id = ? OR email = ? ORDER BY id DESC",
                (user["id"], user["email"]),
            ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["goals"] = json.loads(d.pop("goals_json", "[]"))
        out.append(d)
    return {"requests": out, "is_admin": user["role"] == "admin"}


@app.patch("/api/requests/{req_id}")
def api_update_request_status(req_id: int, body: TrackingStatusUpdate, request: Request):
    user = get_current_user(request)
    if not user or user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Admin access required.")
    if body.status not in ("pending", "reviewed", "active"):
        raise HTTPException(status_code=400, detail="Invalid status.")
    with get_conn() as conn:
        conn.execute("UPDATE tracking_requests SET status = ? WHERE id = ?", (body.status, req_id))
    return {"id": req_id, "status": body.status}


@app.get("/api/sample-csv")
def api_sample_csv():
    ensure_db()
    with get_conn() as conn:
        rows = conn.execute(
            """SELECT timestamp, occupancy_count AS occupancy, outdoor_temp_c AS temp,
                      hvac_kwh, lighting_kwh, plug_kwh, total_kwh AS kwh
               FROM hourly_readings WHERE building_id = 'B001' ORDER BY timestamp DESC LIMIT 168"""
        ).fetchall()
    rows = list(reversed(rows))
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["timestamp", "occupancy", "temp", "hvac_kwh", "lighting_kwh", "plug_kwh", "kwh"])
    for r in rows:
        writer.writerow([r["timestamp"], r["occupancy"], r["temp"], r["hvac_kwh"], r["lighting_kwh"], r["plug_kwh"], r["kwh"]])
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=sample_building_meter.csv"},
    )


@app.post("/api/buildings/upload")
async def api_upload_building(
    request: Request,
    building_name: str = Form(...),
    building_type: str = Form("Office"),
    area_sqm: float = Form(1500.0),
    tariff_inr: float = Form(8.0),
    has_solar: bool = Form(True),
    file: UploadFile = File(...),
):
    user = get_current_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="Please sign in before uploading meter data.")
    raw = await file.read()
    try:
        result = process_uploaded_csv(
            file_bytes=raw,
            building_name=building_name.strip(),
            building_type=building_type,
            area_sqm=area_sqm,
            tariff_inr=tariff_inr,
            has_solar=has_solar,
            owner_user_id=user["id"],
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return result


# ------------------------------------------------------------------
# Core Telemetry, 4-Helper ML & Simulation APIs
# ------------------------------------------------------------------
@app.get("/api/overview")
def api_overview(request: Request):
    ensure_db()
    user = get_current_user(request)
    uid = user["id"] if user else -1

    with get_conn() as conn:
        cur = conn.cursor()
        agg = cur.execute(
            """
            SELECT
                SUM(total_kwh) AS total_kwh,
                SUM(hvac_kwh) AS hvac_kwh,
                SUM(lighting_kwh) AS lighting_kwh,
                SUM(plug_kwh) AS plug_kwh,
                SUM(cost_inr) AS total_cost,
                SUM(anomaly_label) AS total_anomalies,
                AVG(occupancy_count) AS avg_occ
            FROM hourly_readings r
            JOIN buildings b ON r.building_id = b.building_id
            WHERE b.owner_user_id IS NULL
            """
        ).fetchone()
        peak = cur.execute(
            """
            SELECT MAX(s) AS peak_kw FROM (
                SELECT SUM(r.total_kwh) AS s
                FROM hourly_readings r
                JOIN buildings b ON r.building_id = b.building_id
                WHERE b.owner_user_id IS NULL
                GROUP BY r.timestamp
            )
            """
        ).fetchone()

        b_rows = cur.execute(
            """
            SELECT
                b.building_id,
                b.name,
                b.building_type,
                b.has_solar,
                b.owner_user_id,
                b.area_sqm,
                b.floors,
                b.tariff_inr,
                b.intelligence_score,
                SUM(r.total_kwh) AS total_kwh,
                AVG(r.total_kwh) AS avg_kwh,
                SUM(r.cost_inr) AS total_cost_inr,
                SUM(r.anomaly_label) AS anomalies,
                AVG(r.occupancy_count) AS avg_occupancy,
                SUM(p.opt_energy_kwh) AS total_opt_kwh
            FROM buildings b
            JOIN hourly_readings r ON b.building_id = r.building_id
            JOIN ml_predictions p ON r.building_id = p.building_id AND r.timestamp = p.timestamp
            WHERE b.owner_user_id IS NULL OR b.owner_user_id = ?
            GROUP BY b.building_id
            ORDER BY CASE WHEN b.owner_user_id IS NULL THEN 0 ELSE 1 END, b.building_id
            """,
            (uid,),
        ).fetchall()

        m_row = cur.execute(
            "SELECT payload_json FROM model_metrics WHERE metric_group = 'all_metrics' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        metrics = json.loads(m_row["payload_json"]) if m_row else {}

    total_kwh = float(agg["total_kwh"] or 0.0)
    hvac_sum = float(agg["hvac_kwh"] or 0.0)
    light_sum = float(agg["lighting_kwh"] or 0.0)
    plug_sum = float(agg["plug_kwh"] or 0.0)
    sub_total = max(1.0, hvac_sum + light_sum + plug_sum)
    buildings = [
        {
            "building_id": r["building_id"],
            "name": r["name"] or r["building_id"],
            "building_type": r["building_type"] or "Office",
            "has_solar": bool(r["has_solar"]) if r["has_solar"] is not None else True,
            "is_custom": r["owner_user_id"] is not None,
            "area_sqm": int(r["area_sqm"]),
            "floors": int(r["floors"]),
            "tariff_inr": float(r["tariff_inr"]),
            "total_kwh": round(float(r["total_kwh"]), 1),
            "avg_kwh": round(float(r["avg_kwh"]), 2),
            "total_cost_inr": round(float(r["total_cost_inr"]), 0),
            "anomalies": int(r["anomalies"]),
            "avg_occupancy": round(float(r["avg_occupancy"]), 1),
            "score": float(r["intelligence_score"]),
            "total_opt_kwh": round(float(r["total_opt_kwh"]), 1),
        }
        for r in b_rows
    ]

    return {
        "kpis": {
            "total_kwh": round(total_kwh, 1),
            "total_cost_inr": round(float(agg["total_cost"] or 0.0), 0),
            "total_anomalies": int(agg["total_anomalies"] or 0),
            "avg_occupancy": round(float(agg["avg_occ"] or 0.0), 1),
            "campus_peak_kwh": round(float(peak["peak_kw"] or 0.0), 1),
            "co2_tonnes": round(total_kwh * 0.716 / 1000.0, 2),
        },
        "load_split": {
            "hvac_pct": round(hvac_sum / sub_total * 100.0, 1),
            "plug_pct": round(plug_sum / sub_total * 100.0, 1),
            "lighting_pct": round(light_sum / sub_total * 100.0, 1),
        },
        "buildings": buildings,
        "metrics": metrics,
    }


@app.get("/api/timeseries")
def api_timeseries(
    building_id: str = Query("B001"),
    hours: int = Query(168, ge=24, le=720),
):
    ensure_db()
    with get_conn() as conn:
        cur = conn.cursor()
        if building_id == "ALL":
            rows = cur.execute(
                """
                SELECT * FROM (
                    SELECT
                        r.timestamp,
                        SUM(r.total_kwh) AS actual_kwh,
                        SUM(p.pred_energy_kwh) AS predicted_kwh,
                        SUM(p.opt_energy_kwh) AS opt_kwh,
                        SUM(r.hvac_kwh) AS hvac_kwh,
                        SUM(r.lighting_kwh) AS lighting_kwh,
                        SUM(r.plug_kwh) AS plug_kwh,
                        SUM(r.occupancy_count) AS occupancy,
                        SUM(p.pred_occupancy) AS predicted_occupancy,
                        AVG(r.outdoor_temp_c) AS outdoor_temp,
                        AVG(r.indoor_temp_c) AS indoor_temp,
                        SUM(r.cost_inr) AS cost_inr,
                        MAX(p.combined_anomaly) AS anomaly,
                        CASE WHEN MAX(p.combined_anomaly) > 0 THEN 'Campus Anomaly' ELSE 'None' END AS anomaly_type,
                        'See individual building' AS recommended_action
                    FROM hourly_readings r
                    JOIN buildings b ON r.building_id = b.building_id
                    JOIN ml_predictions p ON r.building_id = p.building_id AND r.timestamp = p.timestamp
                    WHERE b.owner_user_id IS NULL
                    GROUP BY r.timestamp
                    ORDER BY r.timestamp DESC
                    LIMIT ?
                ) ORDER BY timestamp ASC
                """,
                (hours,),
            ).fetchall()
        else:
            exists = cur.execute("SELECT 1 FROM buildings WHERE building_id = ?", (building_id,)).fetchone()
            if not exists:
                raise HTTPException(status_code=404, detail=f"Unknown building_id: {building_id}")
            rows = cur.execute(
                """
                SELECT * FROM (
                    SELECT
                        r.timestamp,
                        r.total_kwh AS actual_kwh,
                        p.pred_energy_kwh AS predicted_kwh,
                        p.opt_energy_kwh AS opt_kwh,
                        r.hvac_kwh,
                        r.lighting_kwh,
                        r.plug_kwh,
                        r.occupancy_count AS occupancy,
                        p.pred_occupancy AS predicted_occupancy,
                        r.outdoor_temp_c AS outdoor_temp,
                        r.indoor_temp_c AS indoor_temp,
                        r.cost_inr,
                        p.combined_anomaly AS anomaly,
                        CASE WHEN r.anomaly_type = 'None' AND p.zscore_anomaly = 1 THEN 'Residual Z-Score Spike' ELSE r.anomaly_type END AS anomaly_type,
                        r.recommended_action
                    FROM hourly_readings r
                    JOIN ml_predictions p ON r.building_id = p.building_id AND r.timestamp = p.timestamp
                    WHERE r.building_id = ?
                    ORDER BY r.timestamp DESC
                    LIMIT ?
                ) ORDER BY timestamp ASC
                """,
                (building_id, hours),
            ).fetchall()

    records = [
        {
            "timestamp": r["timestamp"],
            "actual_kwh": round(float(r["actual_kwh"]), 2),
            "predicted_kwh": round(float(r["predicted_kwh"]), 2),
            "opt_kwh": round(float(r["opt_kwh"]), 2),
            "hvac_kwh": round(float(r["hvac_kwh"]), 2),
            "lighting_kwh": round(float(r["lighting_kwh"]), 2),
            "plug_kwh": round(float(r["plug_kwh"]), 2),
            "occupancy": int(round(float(r["occupancy"]))),
            "predicted_occupancy": round(float(r["predicted_occupancy"]), 1),
            "outdoor_temp": round(float(r["outdoor_temp"]), 1),
            "indoor_temp": round(float(r["indoor_temp"]), 1),
            "cost_inr": round(float(r["cost_inr"]), 2),
            "anomaly": int(r["anomaly"]),
            "anomaly_type": str(r["anomaly_type"]),
            "recommended_action": str(r["recommended_action"]),
        }
        for r in rows
    ]
    anomalies = [rec for rec in records if rec["anomaly"] == 1]
    return {"building_id": building_id, "hours": len(records), "series": records, "anomalies": anomalies}


@app.get("/api/3d-state")
def api_3d_state(hour_offset: int = Query(0, ge=0, le=167)):
    ensure_db()
    with get_conn() as conn:
        cur = conn.cursor()
        ts_rows = cur.execute(
            """
            SELECT timestamp FROM (
                SELECT DISTINCT r.timestamp
                FROM hourly_readings r
                JOIN buildings b ON r.building_id = b.building_id
                WHERE b.owner_user_id IS NULL
                ORDER BY r.timestamp DESC LIMIT 168
            ) ORDER BY timestamp ASC
            """
        ).fetchall()
        if not ts_rows:
            raise HTTPException(status_code=500, detail="No readings in database.")
        idx = min(hour_offset, len(ts_rows) - 1)
        target_ts = ts_rows[idx]["timestamp"]

        rows = cur.execute(
            """
            SELECT
                b.area_sqm, b.intelligence_score,
                r.*,
                p.pred_occupancy, p.pred_energy_kwh, p.opt_energy_kwh,
                p.opt_hvac_on, p.opt_setpoint_c, p.residual_kwh, p.zscore_anomaly, p.combined_anomaly
            FROM hourly_readings r
            JOIN buildings b ON r.building_id = b.building_id
            JOIN ml_predictions p ON r.building_id = p.building_id AND r.timestamp = p.timestamp
            WHERE r.timestamp = ? AND b.owner_user_id IS NULL
            ORDER BY r.building_id ASC
            """,
            (target_ts,),
        ).fetchall()

    buildings = []
    total_load = total_hvac = total_lighting = total_plug = total_cost = total_opt = 0.0
    for r in rows:
        tot = float(r["total_kwh"])
        opt_val = float(r["opt_energy_kwh"])
        hvac = float(r["hvac_kwh"])
        light = float(r["lighting_kwh"])
        plug = float(r["plug_kwh"])
        total_load += tot
        total_opt += opt_val
        total_hvac += hvac
        total_lighting += light
        total_plug += plug
        total_cost += float(r["cost_inr"])

        anom_flag = int(r["combined_anomaly"])
        anom_type = str(r["anomaly_type"])
        if anom_type == "None" and int(r["zscore_anomaly"]) == 1:
            anom_type = "Residual Z-Score Spike"

        buildings.append(
            {
                "building_id": r["building_id"],
                "area_sqm": int(r["area_sqm"]),
                "total_kwh": round(tot, 2),
                "predicted_kwh": round(float(r["pred_energy_kwh"]), 2),
                "opt_kwh": round(opt_val, 2),
                "hvac_kwh": round(hvac, 2),
                "lighting_kwh": round(light, 2),
                "plug_kwh": round(plug, 2),
                "hvac_on": int(r["hvac_on"]),
                "lighting_on": int(r["lighting_on"]),
                "hvac_setpoint_c": float(r["hvac_setpoint_c"]),
                "opt_hvac_on": int(r["opt_hvac_on"]),
                "opt_setpoint_c": float(r["opt_setpoint_c"]),
                "occupancy_count": int(r["occupancy_count"]),
                "pred_occupancy": round(float(r["pred_occupancy"]), 1),
                "occupancy_rate": round(float(r["occupancy_rate"]), 3),
                "indoor_temp_c": round(float(r["indoor_temp_c"]), 1),
                "outdoor_temp_c": round(float(r["outdoor_temp_c"]), 1),
                "weather_condition": str(r["weather_condition"]),
                "cost_inr": round(float(r["cost_inr"]), 2),
                "anomaly_label": anom_flag,
                "anomaly_type": anom_type,
                "recommended_action": str(r["recommended_action"]),
                "score": float(r["intelligence_score"]),
                "o": round(float(r["pred_occupancy"]), 1),
                "exp": round(float(r["pred_energy_kwh"]), 2),
                "p": round(tot, 2),
                "opt": round(opt_val, 2),
                "anom": bool(anom_flag),
            }
        )

    hr = int(rows[0]["hour"])
    weather = str(rows[0]["weather_condition"])
    daylight = max(0.0, float(np.sin(np.pi * (hr - 6) / 12.0))) if 6 <= hr <= 18 else 0.0
    weather_factor = {"Clear": 1.0, "Cloudy": 0.55, "Rainy": 0.25}.get(weather, 0.7)
    solar_supply_kw = round(daylight * weather_factor * 95.0, 2)
    grid_supply_kw = round(max(0.0, total_load - solar_supply_kw), 2)

    return {
        "timestamp": target_ts,
        "hour": hr,
        "weather_condition": weather,
        "outdoor_temp_c": round(float(np.mean([float(r["outdoor_temp_c"]) for r in rows])), 1),
        "power_supply": {
            "total_demand_kw": round(total_load, 2),
            "optimized_demand_kw": round(total_opt, 2),
            "grid_supply_kw": grid_supply_kw,
            "solar_supply_kw": solar_supply_kw,
            "hvac_total_kw": round(total_hvac, 2),
            "lighting_total_kw": round(total_lighting, 2),
            "plug_total_kw": round(total_plug, 2),
            "total_cost_inr_hr": round(total_cost, 2),
        },
        "buildings": buildings,
    }


@app.post("/api/simulate")
def api_simulate(req: SimulationRequest):
    ensure_db()
    with get_conn() as conn:
        cur = conn.cursor()
        if req.building_id == "ALL":
            rows = cur.execute(
                """SELECT r.occupancy_count, r.hvac_kwh, r.lighting_kwh, r.plug_kwh, r.total_kwh
                   FROM hourly_readings r
                   JOIN buildings b ON r.building_id = b.building_id
                   WHERE b.owner_user_id IS NULL"""
            ).fetchall()
            tariff = 8.0
        else:
            b = cur.execute("SELECT tariff_inr FROM buildings WHERE building_id = ?", (req.building_id,)).fetchone()
            if not b:
                raise HTTPException(status_code=404, detail=f"Unknown building_id: {req.building_id}")
            tariff = float(b["tariff_inr"])
            rows = cur.execute(
                "SELECT occupancy_count, hvac_kwh, lighting_kwh, plug_kwh, total_kwh FROM hourly_readings WHERE building_id = ?",
                (req.building_id,),
            ).fetchall()

        occ = np.array([r["occupancy_count"] for r in rows], dtype=float)
        base_hvac = np.array([r["hvac_kwh"] for r in rows], dtype=float)
        base_light = np.array([r["lighting_kwh"] for r in rows], dtype=float)
        base_plug = np.array([r["plug_kwh"] for r in rows], dtype=float)
        base_total = np.array([r["total_kwh"] for r in rows], dtype=float)

        sim_hvac = base_hvac.copy()
        if req.setpoint_delta_c > 0:
            sim_hvac = sim_hvac * max(0.65, 1.0 - 0.05 * req.setpoint_delta_c)
        elif req.setpoint_delta_c < 0:
            sim_hvac = sim_hvac * (1.0 + 0.06 * abs(req.setpoint_delta_c))

        if req.empty_hvac_standby:
            sim_hvac = np.where(occ == 0, sim_hvac * 0.25, sim_hvac)

        sim_light = np.where(occ == 0, base_light * 0.15, base_light) if req.empty_lighting_off else base_light.copy()
        sim_grid_kwh = (sim_hvac + sim_light + base_plug) * (1.0 - req.solar_offset_pct / 100.0)

        base_kwh_sum = float(base_total.sum())
        sim_kwh_sum = float(sim_grid_kwh.sum())
        saved_kwh = max(0.0, base_kwh_sum - sim_kwh_sum)
        base_cost = base_kwh_sum * tariff
        sim_cost = sim_kwh_sum * tariff
        saved_inr = max(0.0, base_cost - sim_cost)
        saved_co2_kg = saved_kwh * req.emission_factor_kg_per_kwh

        if req.save:
            cur.execute(
                """INSERT INTO simulation_runs (
                    created_at, building_id, setpoint_delta_c, empty_lighting_off,
                    empty_hvac_standby, solar_offset_pct, baseline_kwh, simulated_grid_kwh,
                    kwh_saved, cost_saved_inr, co2_saved_kg
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    datetime.now(timezone.utc).isoformat(),
                    req.building_id,
                    req.setpoint_delta_c,
                    int(req.empty_lighting_off),
                    int(req.empty_hvac_standby),
                    req.solar_offset_pct,
                    round(base_kwh_sum, 1),
                    round(sim_kwh_sum, 1),
                    round(saved_kwh, 1),
                    round(saved_inr, 0),
                    round(saved_co2_kg, 1),
                ),
            )

    return {
        "building_id": req.building_id,
        "note": "Simulated scenario saved to SQLite (requires BMS validation for live control).",
        "baseline_kwh": round(base_kwh_sum, 1),
        "simulated_grid_kwh": round(sim_kwh_sum, 1),
        "kwh_saved": round(saved_kwh, 1),
        "pct_reduction": round((saved_kwh / base_kwh_sum * 100.0) if base_kwh_sum else 0.0, 1),
        "baseline_cost_inr": round(base_cost, 0),
        "simulated_cost_inr": round(sim_cost, 0),
        "cost_saved_inr": round(saved_inr, 0),
        "co2_saved_kg": round(saved_co2_kg, 1),
    }


@app.get("/api/simulations")
def api_simulations(limit: int = Query(10, ge=1, le=50)):
    ensure_db()
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM simulation_runs ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return {"runs": [dict(r) for r in rows]}


@app.get("/api/bdg2-validation")
def api_bdg2_validation(building_id: Optional[str] = None):
    ensure_db()
    with get_conn() as conn:
        cur = conn.cursor()
        b_rows = cur.execute("SELECT DISTINCT building_id FROM bdg2_validation ORDER BY building_id").fetchall()
        buildings = [r["building_id"] for r in b_rows]
        sel = building_id if building_id in buildings else buildings[0]
        rows = cur.execute(
            "SELECT timestamp, actual_kwh, predicted_kwh, air_temp_c FROM bdg2_validation WHERE building_id = ? ORDER BY timestamp ASC",
            (sel,),
        ).fetchall()
        m_row = cur.execute(
            "SELECT payload_json FROM model_metrics WHERE metric_group = 'all_metrics' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        metrics = json.loads(m_row["payload_json"]) if m_row else {}

    return {
        "summary": metrics.get("bdg2_real_validation", {}),
        "selected_building": sel,
        "buildings": buildings,
        "series": [
            {
                "timestamp": r["timestamp"],
                "actual_kwh": round(float(r["actual_kwh"]), 2),
                "predicted_kwh": round(float(r["predicted_kwh"]), 2),
                "air_temp_c": round(float(r["air_temp_c"]), 1),
            }
            for r in rows
        ],
    }
