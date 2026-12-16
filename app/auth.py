import hashlib
import hmac
import os
import secrets
from datetime import datetime, timezone
from typing import Optional

from authlib.integrations.starlette_client import OAuth
from dotenv import load_dotenv
from fastapi import Request, Response
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

from app.db import get_conn

load_dotenv()

SESSION_SECRET = os.getenv("SESSION_SECRET", "ps21-dev-secret-change-in-prod")
BASE_URL = os.getenv("BASE_URL", "http://127.0.0.1:8000").rstrip("/")
COOKIE_NAME = "ps21_session"

GITHUB_CLIENT_ID = os.getenv("GITHUB_CLIENT_ID", "").strip()
GITHUB_CLIENT_SECRET = os.getenv("GITHUB_CLIENT_SECRET", "").strip()
GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "").strip()
GOOGLE_CLIENT_SECRET = os.getenv("GOOGLE_CLIENT_SECRET", "").strip()

serializer = URLSafeTimedSerializer(SESSION_SECRET)

oauth = OAuth()
if GITHUB_CLIENT_ID and GITHUB_CLIENT_SECRET:
    oauth.register(
        name="github",
        client_id=GITHUB_CLIENT_ID,
        client_secret=GITHUB_CLIENT_SECRET,
        access_token_url="https://github.com/login/oauth/access_token",
        authorize_url="https://github.com/login/oauth/authorize",
        api_base_url="https://api.github.com/",
        client_kwargs={"scope": "user:email"},
    )

if GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET:
    oauth.register(
        name="google",
        client_id=GOOGLE_CLIENT_ID,
        client_secret=GOOGLE_CLIENT_SECRET,
        server_metadata_url="https://accounts.google.com/.well-known/openid-configuration",
        client_kwargs={"scope": "openid email profile"},
    )


def oauth_status():
    return {
        "github_configured": bool(GITHUB_CLIENT_ID and GITHUB_CLIENT_SECRET),
        "google_configured": bool(GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET),
        "base_url": BASE_URL,
    }


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return f"{salt}${dk.hex()}"


def verify_password(password: str, stored: Optional[str]) -> bool:
    if not stored or "$" not in stored:
        return False
    salt, hex_hash = stored.split("$", 1)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return hmac.compare_digest(dk.hex(), hex_hash)


def set_session_cookie(response: Response, user: dict):
    token = serializer.dumps({"uid": user["id"], "role": user["role"]})
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=7 * 86400,
        path="/",
    )


def clear_session_cookie(response: Response):
    response.delete_cookie(key=COOKIE_NAME, path="/")


def get_current_user(request: Request) -> Optional[dict]:
    token = request.cookies.get(COOKIE_NAME)
    if not token:
        return None
    try:
        data = serializer.loads(token, max_age=7 * 86400)
    except (BadSignature, SignatureExpired):
        return None
    uid = data.get("uid")
    if not uid:
        return None
    with get_conn() as conn:
        row = conn.execute(
            "SELECT id, email, name, provider, role, created_at FROM users WHERE id = ?",
            (uid,),
        ).fetchone()
    return dict(row) if row else None


def upsert_oauth_user(email: str, name: str, provider: str, force_role: Optional[str] = None) -> dict:
    email_clean = email.strip().lower()
    with get_conn() as conn:
        cur = conn.cursor()
        existing = cur.execute(
            "SELECT id, email, name, provider, role, created_at FROM users WHERE email = ?",
            (email_clean,),
        ).fetchone()
        if existing:
            return dict(existing)

        total_users = cur.execute("SELECT COUNT(*) FROM users").fetchone()[0]
        role = force_role or ("admin" if total_users == 0 else "user")
        now = datetime.now(timezone.utc).isoformat()
        cur.execute(
            "INSERT INTO users (email, name, provider, password_hash, role, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (email_clean, name.strip() or email_clean.split("@")[0], provider, None, role, now),
        )
        uid = cur.lastrowid
        row = cur.execute(
            "SELECT id, email, name, provider, role, created_at FROM users WHERE id = ?",
            (uid,),
        ).fetchone()
        return dict(row)
