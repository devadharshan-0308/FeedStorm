import http.cookiejar
import json
import sqlite3
import urllib.request

from app.db import DB_PATH

BASE = "http://127.0.0.1:8000"
cj = http.cookiejar.CookieJar()
opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))


def call(method, path, body=None, headers=None):
    data = body if isinstance(body, bytes) else (json.dumps(body).encode("utf-8") if body is not None else None)
    hdrs = headers or ({"Content-Type": "application/json"} if body is not None and not isinstance(body, bytes) else {})
    req = urllib.request.Request(BASE + path, data=data, headers=hdrs, method=method)
    with opener.open(req, timeout=15) as resp:
        return resp.status, resp.read()


for page in ["/", "/twin", "/api/overview", "/api/3d-state?hour_offset=140", "/api/timeseries?building_id=B004&hours=24", "/api/bdg2-validation"]:
    st, raw = call("GET", page)
    print(f"GET {page} -> {st} ({len(raw)} bytes)")

# Test public tracking request intake
st, raw = call("POST", "/api/requests", {
    "org_name": "Verify Campus",
    "contact_name": "Test Admin",
    "email": "verify@ps21.local",
    "building_type": "Campus",
    "area_sqm": 2000,
    "monthly_bill_inr": 150000,
    "has_solar": True,
    "goals": ["Energy Consumption", "Anomaly Alerts"],
})
req_id = json.loads(raw)["id"]
print(f"POST /api/requests -> {st} (id={req_id})")

# Test Demo Admin login + session cookie
st, raw = call("POST", "/api/auth/demo", {"role": "admin"})
print(f"POST /api/auth/demo -> {st} {raw.decode('utf-8')}")

st, raw = call("GET", "/api/auth/me")
me = json.loads(raw)
print(f"GET /api/auth/me -> {st} user={me['user']['email']} role={me['user']['role']}")

st, raw = call("GET", "/api/requests")
reqs = json.loads(raw)
print(f"GET /api/requests -> {st} count={len(reqs['requests'])} is_admin={reqs['is_admin']}")

# Test sample CSV download + custom 4-helper ML CSV upload
st, csv_bytes = call("GET", "/api/sample-csv")
print(f"GET /api/sample-csv -> {st} ({len(csv_bytes)} bytes)")

boundary = "----PS21Boundary"
parts = []
for k, v in [("building_name", "Verify Uploaded Office"), ("building_type", "Office"), ("area_sqm", "1600"), ("tariff_inr", "8.5"), ("has_solar", "true")]:
    parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode("utf-8"))
parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"sample.csv\"\r\nContent-Type: text/csv\r\n\r\n".encode("utf-8"))
parts.append(csv_bytes)
parts.append(f"\r\n--{boundary}--\r\n".encode("utf-8"))
multipart_body = b"".join(parts)

st, raw = call("POST", "/api/buildings/upload", body=multipart_body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
up_res = json.loads(raw)
print(f"POST /api/buildings/upload -> {st} {up_res}")

# Verify uploaded building works in /api/timeseries
bid = up_res["building_id"]
st, raw = call("GET", f"/api/timeseries?building_id={bid}&hours=24")
print(f"GET /api/timeseries?building_id={bid} -> {st} ({len(json.loads(raw)['series'])} pts)")

st, raw = call("GET", "/api/ai/status")
print(f"GET /api/ai/status -> {st} {raw}")
st, raw = call("POST", "/api/ai/chat", {"question": "How much can I save?", "building_id": "B004"})
chat_data = json.loads(raw)
print(f"POST /api/ai/chat -> {st} mode={chat_data.get('mode')} tools={chat_data.get('tools_used')}")

st, raw = call("POST", "/api/tneb-bill", {"connection_type": "LT-IA", "total_units": 450, "billing_months": 2})
ltia = json.loads(raw)
assert ltia["total_bill_inr"] == 1255.0, f"Expected 1255.0, got {ltia}"
print(f"POST /api/tneb-bill (LT-IA) -> {st} total=Rs.{ltia['total_bill_inr']}")

st, raw = call("POST", "/api/tneb-bill", {"connection_type": "LT-V", "total_units": 1000, "sanctioned_kw": 10, "billing_months": 2})
ltv = json.loads(raw)
assert ltv["total_bill_inr"] == 13172.5, f"Expected 13172.5, got {ltv}"
print(f"POST /api/tneb-bill (LT-V) -> {st} total=Rs.{ltv['total_bill_inr']}")

st, raw = call("POST", "/api/tneb-bill", {"connection_type": "HT-III", "total_units": 90000, "peak_units": 20000, "night_units": 5000, "contract_kva": 500, "recorded_max_kva": 400})
ht3 = json.loads(raw)
assert ht3["total_bill_inr"] == 1221060.0, f"Expected 1221060.0, got {ht3}"
print(f"POST /api/tneb-bill (HT-III) -> {st} total=Rs.{ht3['total_bill_inr']}")

st, raw = call("GET", "/api/monthly-calendar?building_id=B004")
mc = json.loads(raw)
assert len(mc["days"]) >= 28, f"Expected full month days, got {len(mc['days'])}"
print(f"GET /api/monthly-calendar?building_id=B004 -> {st} (month={mc['month_label']}, days={len(mc['days'])}, bill=Rs.{mc['projected_monthly_bill_inr']})")

# Clean up automated test rows so user starts with a clean DB
conn = sqlite3.connect(DB_PATH)
conn.execute("DELETE FROM tracking_requests WHERE id = ?", (req_id,))
conn.execute("DELETE FROM hourly_readings WHERE building_id = ?", (bid,))
conn.execute("DELETE FROM ml_predictions WHERE building_id = ?", (bid,))
conn.execute("DELETE FROM buildings WHERE building_id = ?", (bid,))
conn.commit()
conn.close()
print("Cleaned up automated test records. All end-to-end checks passed!")
