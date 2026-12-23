"""FeedStorm MCP Server exposing building energy data, waste alerts, and bill savings."""

from typing import Any, Dict, List

import numpy as np
from mcp.server.mcpserver import MCPServer

from app.db import get_conn, init_db
from app.tneb_tariff import (
    calculate_bill_from_hourly,
    calculate_ht_iii_bill,
    calculate_lt_ia_bill,
    calculate_lt_v_bill,
    is_htiii_peak_hour,
)

mcp = MCPServer("FeedStorm Energy Assistant")


def _compute_simulation(
    building_id: str,
    setpoint_delta_c: float = 1.5,
    empty_lighting_off: bool = True,
    empty_hvac_standby: bool = True,
    solar_offset_pct: float = 20.0,
    pre_cool_before_6am: bool = False,
    emission_factor_kg_per_kwh: float = 0.716,
) -> Dict[str, Any]:
    """Compute energy, Tamil Nadu EB (LT-V / HT-III) Rupee, and CO2 savings for a building scenario."""
    init_db()
    with get_conn() as conn:
        cur = conn.cursor()
        if building_id == "ALL":
            b_list = cur.execute(
                "SELECT building_id, connection_type, sanctioned_kw, contract_kva FROM buildings WHERE owner_user_id IS NULL"
            ).fetchall()
            if not b_list:
                return {"error": "No buildings found."}
            base_kwh_sum = sim_kwh_sum = base_cost = sim_cost = 0.0
            for b in b_list:
                sub = _compute_simulation(
                    b["building_id"],
                    setpoint_delta_c=setpoint_delta_c,
                    empty_lighting_off=empty_lighting_off,
                    empty_hvac_standby=empty_hvac_standby,
                    solar_offset_pct=solar_offset_pct,
                    pre_cool_before_6am=pre_cool_before_6am,
                    emission_factor_kg_per_kwh=emission_factor_kg_per_kwh,
                )
                if "error" in sub:
                    continue
                base_kwh_sum += sub["baseline_units_kwh"]
                sim_kwh_sum += sub["simulated_grid_units_kwh"]
                base_cost += sub["baseline_cost_inr"]
                sim_cost += sub["simulated_cost_inr"]
            saved_kwh = max(0.0, base_kwh_sum - sim_kwh_sum)
            saved_inr = max(0.0, base_cost - sim_cost)
            return {
                "building_id": "ALL",
                "connection_type": "LT-V + HT-III",
                "tariff_inr_per_unit": 9.40,
                "baseline_units_kwh": round(base_kwh_sum, 1),
                "simulated_grid_units_kwh": round(sim_kwh_sum, 1),
                "units_saved_kwh": round(saved_kwh, 1),
                "pct_reduction": round((saved_kwh / base_kwh_sum * 100.0) if base_kwh_sum else 0.0, 1),
                "baseline_cost_inr": round(base_cost, 0),
                "simulated_cost_inr": round(sim_cost, 0),
                "cost_saved_inr": round(saved_inr, 0),
                "co2_saved_kg": round(saved_kwh * emission_factor_kg_per_kwh, 1),
            }

        b = cur.execute(
            "SELECT tariff_inr, connection_type, sanctioned_kw, contract_kva FROM buildings WHERE building_id = ?",
            (building_id,),
        ).fetchone()
        if not b:
            return {"error": f"Unknown building_id: {building_id}"}
        conn_type = b["connection_type"] or "HT-III"
        sanctioned_kw = float(b["sanctioned_kw"] or 15.0)
        contract_kva = float(b["contract_kva"] or 250.0)
        tariff = float(b["tariff_inr"])
        rows = cur.execute(
            "SELECT hour, occupancy_count, hvac_kwh, lighting_kwh, plug_kwh, total_kwh FROM hourly_readings WHERE building_id = ? ORDER BY timestamp ASC",
            (building_id,),
        ).fetchall()

    if not rows:
        return {"error": f"No readings found for {building_id}"}

    hours = np.array([int(r["hour"]) for r in rows], dtype=int)
    occ = np.array([r["occupancy_count"] for r in rows], dtype=float)
    base_hvac = np.array([r["hvac_kwh"] for r in rows], dtype=float)
    base_light = np.array([r["lighting_kwh"] for r in rows], dtype=float)
    base_plug = np.array([r["plug_kwh"] for r in rows], dtype=float)
    base_total = np.array([r["total_kwh"] for r in rows], dtype=float)

    sim_hvac = base_hvac.copy()
    if setpoint_delta_c > 0:
        sim_hvac = sim_hvac * max(0.65, 1.0 - 0.05 * setpoint_delta_c)
    elif setpoint_delta_c < 0:
        sim_hvac = sim_hvac * (1.0 + 0.06 * abs(setpoint_delta_c))

    if empty_hvac_standby:
        sim_hvac = np.where(occ == 0, sim_hvac * 0.25, sim_hvac)

    # Pre-cool before 6 AM: shift 30% of 6-10 AM peak HVAC load to 5 AM normal slot
    if pre_cool_before_6am:
        morning_peak_mask = (hours >= 6) & (hours < 10)
        shifted_total = float(sim_hvac[morning_peak_mask].sum()) * 0.30
        sim_hvac[morning_peak_mask] *= 0.70
        pre_mask = hours == 5
        if pre_mask.any():
            sim_hvac[pre_mask] += shifted_total / float(pre_mask.sum())

    sim_light = np.where(occ == 0, base_light * 0.15, base_light) if empty_lighting_off else base_light.copy()
    sim_grid_kwh = (sim_hvac + sim_light + base_plug) * (1.0 - solar_offset_pct / 100.0)

    base_bill = calculate_bill_from_hourly(
        conn_type, zip(hours, base_total), sanctioned_kw=sanctioned_kw, contract_kva=contract_kva
    )
    sim_bill = calculate_bill_from_hourly(
        conn_type, zip(hours, sim_grid_kwh), sanctioned_kw=sanctioned_kw, contract_kva=contract_kva
    )

    base_kwh_sum = float(base_total.sum())
    sim_kwh_sum = float(sim_grid_kwh.sum())
    saved_kwh = max(0.0, base_kwh_sum - sim_kwh_sum)
    base_cost = float(base_bill["total_bill_inr"])
    sim_cost = float(sim_bill["total_bill_inr"])
    saved_inr = max(0.0, base_cost - sim_cost)
    saved_co2_kg = saved_kwh * emission_factor_kg_per_kwh

    return {
        "building_id": building_id,
        "connection_type": conn_type,
        "tariff_inr_per_unit": tariff,
        "baseline_units_kwh": round(base_kwh_sum, 1),
        "simulated_grid_units_kwh": round(sim_kwh_sum, 1),
        "units_saved_kwh": round(saved_kwh, 1),
        "pct_reduction": round((saved_kwh / base_kwh_sum * 100.0) if base_kwh_sum else 0.0, 1),
        "baseline_cost_inr": round(base_cost, 0),
        "simulated_cost_inr": round(sim_cost, 0),
        "cost_saved_inr": round(saved_inr, 0),
        "co2_saved_kg": round(saved_co2_kg, 1),
        "baseline_tneb_bill": base_bill,
        "simulated_tneb_bill": sim_bill,
    }


@mcp.tool()
def list_buildings() -> List[Dict[str, Any]]:
    """List all buildings tracked in FeedStorm with their area, tariff, and Health Score."""
    init_db()
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT b.building_id, b.name, b.area_sqm, b.tariff_inr, b.intelligence_score,
                   COUNT(r.id) AS hours_tracked, COALESCE(SUM(r.total_kwh), 0) AS total_units_kwh
            FROM buildings b
            LEFT JOIN hourly_readings r ON b.building_id = r.building_id
            WHERE b.owner_user_id IS NULL
            GROUP BY b.building_id
            ORDER BY b.building_id ASC
            """
        ).fetchall()
    return [
        {
            "building_id": r["building_id"],
            "name": r["name"],
            "area_sqm": int(r["area_sqm"]),
            "tariff_inr": float(r["tariff_inr"]),
            "health_score": round(float(r["intelligence_score"]), 1),
            "hours_tracked": int(r["hours_tracked"]),
            "total_units_kwh": round(float(r["total_units_kwh"]), 1),
        }
        for r in rows
    ]


@mcp.tool()
def get_building_summary(building_id: str = "B004") -> Dict[str, Any]:
    """Get a plain summary of power usage (units), electricity bill (INR), Health Score, and waste count for a building."""
    init_db()
    with get_conn() as conn:
        cur = conn.cursor()
        b = cur.execute(
            "SELECT building_id, name, area_sqm, tariff_inr, intelligence_score FROM buildings WHERE building_id = ?",
            (building_id,),
        ).fetchone()
        if not b:
            return {"error": f"Building '{building_id}' not found. Try B001, B002, B003, B004, or B005."}

        agg = cur.execute(
            """
            SELECT COUNT(*) AS hours,
                   SUM(r.total_kwh) AS total_kwh,
                   SUM(r.hvac_kwh) AS ac_kwh,
                   SUM(r.lighting_kwh) AS lighting_kwh,
                   SUM(r.plug_kwh) AS plug_kwh,
                   SUM(r.cost_inr) AS total_cost_inr,
                   AVG(r.total_kwh) AS avg_kw,
                   SUM(CASE WHEN p.combined_anomaly = 1 THEN 1 ELSE 0 END) AS waste_alerts
            FROM hourly_readings r
            LEFT JOIN ml_predictions p ON r.building_id = p.building_id AND r.timestamp = p.timestamp
            WHERE r.building_id = ?
            """,
            (building_id,),
        ).fetchone()

    total_kwh = float(agg["total_kwh"] or 0.0)
    ac_pct = round((float(agg["ac_kwh"] or 0.0) / total_kwh * 100.0), 1) if total_kwh else 0.0
    light_pct = round((float(agg["lighting_kwh"] or 0.0) / total_kwh * 100.0), 1) if total_kwh else 0.0
    plug_pct = round((float(agg["plug_kwh"] or 0.0) / total_kwh * 100.0), 1) if total_kwh else 0.0

    return {
        "building_id": b["building_id"],
        "name": b["name"],
        "area_sqm": int(b["area_sqm"]),
        "tariff_inr_per_unit": float(b["tariff_inr"]),
        "health_score_out_of_100": round(float(b["intelligence_score"]), 1),
        "hours_tracked": int(agg["hours"] or 0),
        "total_units_kwh": round(total_kwh, 1),
        "total_bill_inr": round(float(agg["total_cost_inr"] or 0.0), 0),
        "average_power_kw": round(float(agg["avg_kw"] or 0.0), 1),
        "power_split_pct": {"ac": ac_pct, "lights": light_pct, "plugs_and_pcs": plug_pct},
        "waste_alerts_found": int(agg["waste_alerts"] or 0),
    }


@mcp.tool()
def check_waste_alerts(building_id: str = "B004", limit: int = 5) -> Dict[str, Any]:
    """Find the most recent hours where electricity was wasted (e.g., AC spikes or lights left on in empty rooms)."""
    init_db()
    safe_limit = max(1, min(int(limit), 15))
    with get_conn() as conn:
        rows = conn.execute(
            """
            SELECT r.timestamp, r.hour, r.occupancy_count, r.total_kwh,
                   p.pred_energy_kwh, r.anomaly_type, r.recommended_action
            FROM hourly_readings r
            JOIN ml_predictions p ON r.building_id = p.building_id AND r.timestamp = p.timestamp
            WHERE r.building_id = ? AND p.combined_anomaly = 1
            ORDER BY r.timestamp DESC
            LIMIT ?
            """,
            (building_id, safe_limit),
        ).fetchall()

    alerts = [
        {
            "timestamp": r["timestamp"],
            "hour": int(r["hour"]),
            "people_inside": int(r["occupancy_count"]),
            "actual_units_kwh": round(float(r["total_kwh"]), 1),
            "expected_units_kwh": round(float(r["pred_energy_kwh"]), 1),
            "issue": r["anomaly_type"] if r["anomaly_type"] != "None" else "Unexpected Power Spike",
            "what_to_do": r["recommended_action"],
        }
        for r in rows
    ]
    return {"building_id": building_id, "alert_count_returned": len(alerts), "alerts": alerts}


@mcp.tool()
def calculate_bill_savings(
    building_id: str = "B004",
    setpoint_delta_c: float = 1.5,
    empty_lighting_off: bool = True,
    empty_hvac_standby: bool = True,
    solar_offset_pct: float = 20.0,
    pre_cool_before_6am: bool = False,
) -> Dict[str, Any]:
    """Simulate TNEB units (kWh), Rupees (INR), and kg CO2 saved by adjusting AC, solar, empty-room shutoffs, and pre-cooling before 6 AM."""
    return _compute_simulation(
        building_id=building_id,
        setpoint_delta_c=setpoint_delta_c,
        empty_lighting_off=empty_lighting_off,
        empty_hvac_standby=empty_hvac_standby,
        solar_offset_pct=solar_offset_pct,
        pre_cool_before_6am=pre_cool_before_6am,
    )


@mcp.tool()
def calculate_tneb_bill(
    connection_type: str = "HT-III",
    total_units: float = 90000.0,
    sanctioned_kw: float = 10.0,
    peak_units: float = 20000.0,
    night_units: float = 5000.0,
    contract_kva: float = 500.0,
    recorded_max_kva: float = 400.0,
) -> Dict[str, Any]:
    """Calculate an exact Tamil Nadu EB (LT-IA home, LT-V small office, or HT-III corporate) bill."""
    ctype = connection_type.upper().strip()
    if ctype == "LT-IA":
        return calculate_lt_ia_bill(total_units=total_units, billing_months=2.0)
    if ctype == "LT-V":
        return calculate_lt_v_bill(total_units=total_units, sanctioned_kw=sanctioned_kw, billing_months=2.0)
    return calculate_ht_iii_bill(
        total_units=total_units,
        peak_units=peak_units,
        night_units=night_units,
        contract_kva=contract_kva,
        recorded_max_kva=recorded_max_kva,
        billing_months=1.0,
    )


@mcp.tool()
def get_saving_tips() -> List[Dict[str, str]]:
    """Return FeedStorm's 5 practical electricity-saving guidelines in simple English."""
    return [
        {"rule": "Set AC to 24-25°C + Ceiling Fan", "why": "Raising AC by +1.5°C cuts compressor power by 6-10%, and a fan (75W) keeps the room feeling just as cool."},
        {"rule": "Turn OFF AC & Lights in Empty Rooms", "why": "Running AC in an empty room wastes ~2 kW per unit (₹16/hr) for zero benefit."},
        {"rule": "Use Heavy Appliances During Sunny Hours", "why": "Rooftop solar gives free power from 6 AM to 6 PM, reducing paid Grid units."},
        {"rule": "Unplug Idle PCs & Chargers at Night", "why": "Standby office plugs quietly drain power all night when nobody is working."},
        {"rule": "Watch Red Waste Dots on the 24h Slider", "why": "Red dots show exact hours when usage spiked above normal so you can fix the habit."},
    ]


if __name__ == "__main__":
    mcp.run()
