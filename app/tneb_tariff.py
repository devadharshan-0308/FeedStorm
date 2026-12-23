"""Tamil Nadu EB (TANGEDCO / TNPDCL) Commercial Tariff Engine (LT-V & HT-III)."""

from typing import Any, Dict, Iterable, Tuple

# LT-V (Small Office, billed every 2 months)
LTV_RATE_UPTO_100 = 6.65
LTV_RATE_ABOVE_100 = 10.45
LTV_FIXED_PER_KW_MONTH = 110.0
LTV_DUTY_RATE = 0.05

# HT-III (Big Corporate Office with Central HVAC, billed monthly)
HTIII_ENERGY_RATE = 9.40
HTIII_DEMAND_PER_KVA = 608.0
HTIII_MIN_DEMAND_RATIO = 0.90
HTIII_PEAK_SURCHARGE_RATE = 0.25   # 06:00-10:00 and 18:00-22:00
HTIII_NIGHT_DISCOUNT_RATE = 0.05   # 22:00-05:00
HTIII_TAX_RATE = 0.05


def is_htiii_peak_hour(hour: int) -> bool:
    """Return True for HT-III peak slots: 6-10 AM and 6-10 PM."""
    return (6 <= hour < 10) or (18 <= hour < 22)


def is_htiii_night_hour(hour: int) -> bool:
    """Return True for HT-III off-peak night slot: 10 PM to 5 AM."""
    return hour >= 22 or hour < 5


def tod_slot_label(connection_type: str, hour: int) -> str:
    """Human-readable Time-of-Day slot label for a given connection type and hour."""
    if connection_type in ("LT-V", "LT-IA"):
        return "Flat Slab" if connection_type == "LT-V" else "Home Slab"
    if is_htiii_peak_hour(hour):
        return "Peak (+25%)"
    if is_htiii_night_hour(hour):
        return "Night (-5%)"
    return "Normal"


def hourly_tneb_rate(connection_type: str, hour: int, total_period_units: float = 1000.0) -> float:
    """Marginal energy rate (INR/kWh) for a single hour including ToD adjustment."""
    if connection_type == "LT-IA":
        if total_period_units <= 200.0:
            return 0.0
        if total_period_units <= 400.0:
            return 4.70
        if total_period_units <= 500.0:
            return 6.30
        return 8.40
    if connection_type == "LT-V":
        return LTV_RATE_UPTO_100 if total_period_units <= 100.0 else LTV_RATE_ABOVE_100
    if is_htiii_peak_hour(hour):
        return round(HTIII_ENERGY_RATE * (1.0 + HTIII_PEAK_SURCHARGE_RATE), 4)
    if is_htiii_night_hour(hour):
        return round(HTIII_ENERGY_RATE * (1.0 - HTIII_NIGHT_DISCOUNT_RATE), 4)
    return HTIII_ENERGY_RATE


def calculate_lt_ia_bill(
    total_units: float,
    billing_months: float = 2.0,
) -> Dict[str, Any]:
    """Calculate Tamil Nadu LT-IA domestic (home) bi-monthly telescopic slab bill."""
    units = max(0.0, float(total_units))
    months = max(0.0, float(billing_months))
    energy = 0.0
    free_units = 200.0 if units <= 500.0 else 100.0

    if units <= 500.0:
        if units > 200.0:
            energy += min(units - 200.0, 200.0) * 4.70
        if units > 400.0:
            energy += (units - 400.0) * 6.30
    else:
        energy += min(max(0.0, units - 100.0), 300.0) * 4.70
        energy += min(max(0.0, units - 400.0), 100.0) * 6.30
        energy += min(max(0.0, units - 500.0), 100.0) * 8.40
        energy += min(max(0.0, units - 600.0), 200.0) * 9.45
        energy += min(max(0.0, units - 800.0), 200.0) * 10.50
        energy += max(0.0, units - 1000.0) * 11.55

    eff_rate = round(energy / units, 2) if units > 0 else 0.0
    return {
        "connection_type": "LT-IA",
        "billing_cycle": "Bi-monthly (2 months)" if abs(months - 2.0) < 0.05 else f"{months:.2f} months",
        "units_kwh": round(units, 2),
        "free_units": free_units,
        "unit_rate_inr": eff_rate,
        "energy_charge_inr": round(energy, 2),
        "fixed_charge_inr": 0.0,
        "demand_charge_inr": 0.0,
        "peak_extra_inr": 0.0,
        "night_discount_inr": 0.0,
        "duty_or_tax_inr": 0.0,
        "total_bill_inr": round(energy, 2),
    }


def calculate_lt_v_bill(
    total_units: float,
    sanctioned_kw: float = 10.0,
    billing_months: float = 2.0,
) -> Dict[str, Any]:
    """Calculate Tamil Nadu LT-V commercial bill (billed every 2 months by default)."""
    units = max(0.0, float(total_units))
    kw = max(0.0, float(sanctioned_kw))
    months = max(0.0, float(billing_months))

    unit_rate = LTV_RATE_UPTO_100 if units <= 100.0 else LTV_RATE_ABOVE_100
    energy_charge = units * unit_rate
    fixed_charge = kw * LTV_FIXED_PER_KW_MONTH * months
    duty = energy_charge * LTV_DUTY_RATE
    total_bill = energy_charge + fixed_charge + duty

    return {
        "connection_type": "LT-V",
        "billing_cycle": "Bi-monthly (2 months)" if abs(months - 2.0) < 0.05 else f"{months:.2f} months",
        "units_kwh": round(units, 2),
        "unit_rate_inr": unit_rate,
        "sanctioned_kw": round(kw, 2),
        "energy_charge_inr": round(energy_charge, 2),
        "fixed_charge_inr": round(fixed_charge, 2),
        "demand_charge_inr": 0.0,
        "peak_extra_inr": 0.0,
        "night_discount_inr": 0.0,
        "duty_or_tax_inr": round(duty, 2),
        "total_bill_inr": round(total_bill, 2),
    }


def calculate_ht_iii_bill(
    total_units: float,
    peak_units: float,
    night_units: float,
    contract_kva: float = 500.0,
    recorded_max_kva: float = 400.0,
    billing_months: float = 1.0,
) -> Dict[str, Any]:
    """Calculate Tamil Nadu HT-III corporate bill (monthly energy + ToD + kVA demand + 5% tax)."""
    units = max(0.0, float(total_units))
    peak = max(0.0, float(peak_units))
    night = max(0.0, float(night_units))
    c_kva = max(0.0, float(contract_kva))
    r_kva = max(0.0, float(recorded_max_kva))
    months = max(0.0, float(billing_months))

    energy_charge = units * HTIII_ENERGY_RATE
    billed_kva = max(r_kva, HTIII_MIN_DEMAND_RATIO * c_kva)
    demand_charge = billed_kva * HTIII_DEMAND_PER_KVA * months
    recorded_demand_charge = r_kva * HTIII_DEMAND_PER_KVA * months
    peak_extra = peak * HTIII_ENERGY_RATE * HTIII_PEAK_SURCHARGE_RATE
    night_discount = night * HTIII_ENERGY_RATE * HTIII_NIGHT_DISCOUNT_RATE
    tax = HTIII_TAX_RATE * (energy_charge + peak_extra + recorded_demand_charge)
    total_bill = energy_charge + demand_charge + peak_extra - night_discount + tax

    return {
        "connection_type": "HT-III",
        "billing_cycle": "Monthly (1 month)" if abs(months - 1.0) < 0.05 else f"{months:.2f} months",
        "units_kwh": round(units, 2),
        "peak_units_kwh": round(peak, 2),
        "night_units_kwh": round(night, 2),
        "unit_rate_inr": HTIII_ENERGY_RATE,
        "contract_kva": round(c_kva, 2),
        "recorded_max_kva": round(r_kva, 2),
        "billed_kva": round(billed_kva, 2),
        "energy_charge_inr": round(energy_charge, 2),
        "fixed_charge_inr": 0.0,
        "demand_charge_inr": round(demand_charge, 2),
        "peak_extra_inr": round(peak_extra, 2),
        "night_discount_inr": round(night_discount, 2),
        "duty_or_tax_inr": round(tax, 2),
        "total_bill_inr": round(total_bill, 2),
    }


def calculate_bill_from_hourly(
    connection_type: str,
    hours_and_kwh: Iterable[Tuple[int, float]],
    sanctioned_kw: float = 15.0,
    contract_kva: float = 200.0,
    power_factor: float = 0.95,
) -> Dict[str, Any]:
    """Compute exact Tamil Nadu EB bill for a sequence of (hour, kwh) rows."""
    rows = list(hours_and_kwh)
    if not rows:
        if connection_type == "LT-IA":
            return calculate_lt_ia_bill(0.0, 0.0)
        if connection_type == "LT-V":
            return calculate_lt_v_bill(0.0, sanctioned_kw, 0.0)
        return calculate_ht_iii_bill(0.0, 0.0, 0.0, contract_kva, 0.0, 0.0)

    total_units = sum(float(k) for _, k in rows)
    billing_months = len(rows) / 720.0  # 30 days * 24 hours = 720 hours/month

    if connection_type == "LT-IA":
        return calculate_lt_ia_bill(total_units, billing_months=billing_months)
    if connection_type == "LT-V":
        return calculate_lt_v_bill(total_units, sanctioned_kw=sanctioned_kw, billing_months=billing_months)

    peak_units = sum(float(k) for h, k in rows if is_htiii_peak_hour(int(h)))
    night_units = sum(float(k) for h, k in rows if is_htiii_night_hour(int(h)))
    max_kw = max(float(k) for _, k in rows)
    recorded_max_kva = max_kw / max(0.75, float(power_factor))

    return calculate_ht_iii_bill(
        total_units=total_units,
        peak_units=peak_units,
        night_units=night_units,
        contract_kva=contract_kva,
        recorded_max_kva=recorded_max_kva,
        billing_months=billing_months,
    )


def infer_connection_profile(area_sqm: float, peak_kw: float) -> Dict[str, Any]:
    """Pick LT-V or HT-III and default sanctioned kW / contract kVA from building size & load."""
    if area_sqm < 1500 and peak_kw < 60:
        sanctioned_kw = max(5.0, round(peak_kw * 1.15, 0))
        return {"connection_type": "LT-V", "sanctioned_kw": sanctioned_kw, "contract_kva": 0.0}
    contract_kva = max(100.0, round((peak_kw / 0.95) * 1.15 / 10.0) * 10.0)
    return {"connection_type": "HT-III", "sanctioned_kw": 0.0, "contract_kva": contract_kva}
