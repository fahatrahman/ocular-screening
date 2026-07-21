"""
Auth: password hashing (bcrypt, via passlib) + signed httponly session cookies
(via itsdangerous). Deliberately NOT storing a JWT in localStorage/JS-readable
storage -- httponly cookies can't be read by injected JS, which matters for a tool
that stores medical-image history per user (see website_plan.md section 4).
"""
import bcrypt
from itsdangerous import URLSafeTimedSerializer, BadSignature, SignatureExpired
from fastapi import Request, Depends, HTTPException, status
from sqlalchemy.orm import Session

from . import config
from .database import get_db
from .models import User

_serializer = URLSafeTimedSerializer(config.SECRET_KEY, salt="session-cookie")

SESSION_MAX_AGE_SECONDS = 60 * 60 * 24 * 14  # 14 days


def hash_password(password: str) -> str:
    # Calls the bcrypt library directly (no passlib). passlib 1.7.4's bcrypt
    # backend detection reads bcrypt.__about__.__version__, which bcrypt>=4.1
    # removed -- that mismatch is what was crashing signup/login with a 500.
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except ValueError:
        # malformed/legacy hash -- treat as "does not match" rather than crashing
        return False


def create_session_token(user_id: str) -> str:
    return _serializer.dumps({"user_id": user_id})


def read_session_token(token: str) -> str | None:
    try:
        data = _serializer.loads(token, max_age=SESSION_MAX_AGE_SECONDS)
        return data.get("user_id")
    except (BadSignature, SignatureExpired):
        return None


def get_current_user(request: Request, db: Session = Depends(get_db)) -> User | None:
    """Returns the logged-in User, or None. Does NOT raise -- routes that allow
    both logged-in and anonymous access (e.g. the landing page) can use this
    directly; routes that require login should use require_user() instead."""
    token = request.cookies.get(config.SESSION_COOKIE_NAME)
    if not token:
        return None
    user_id = read_session_token(token)
    if not user_id:
        return None
    return db.query(User).filter(User.id == user_id).first()


def require_user(user: User | None = Depends(get_current_user)) -> User:
    """FastAPI dependency for routes that must be logged in."""
    if user is None:
        raise HTTPException(status_code=status.HTTP_303_SEE_OTHER, headers={"Location": "/login"})
    return user


def is_admin(user: User | None) -> bool:
    return bool(user) and user.email in config.ADMIN_EMAILS


def require_admin(user: User = Depends(require_user)) -> User:
    """FastAPI dependency for admin-only routes. Enforced server-side -- not
    just a hidden nav link -- so a non-admin hitting the URL directly still
    gets blocked."""
    if not is_admin(user):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
    return user
