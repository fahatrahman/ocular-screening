"""
FastAPI app. Routes map directly to the site map in website_plan.md section 2.

Model loading: the InferenceEngine (inference.py) loads once, at import time below
(module-level `get_engine()` call in the startup event) -- never per-request.
"""
import json
import math
import secrets
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode

from fastapi import FastAPI, Request, Depends, UploadFile, File, Form, HTTPException
from fastapi.responses import RedirectResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from . import config, auth, inference, google_auth, report
from .database import get_db, init_db
from .models import User, Scan

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="Ocular Disease Screening (Capstone Demo)")
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10MB, per website_plan.md implementation tips
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}


@app.on_event("startup")
def on_startup():
    init_db()
    # Load the model now, at server startup, not on the first request -- so the
    # first real user doesn't eat a multi-second cold-load penalty.
    inference.get_engine()


def _compute_initials(name: str) -> str:
    parts = [p for p in (name or "").strip().split() if p]
    if not parts:
        return "?"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()


def render(request: Request, template: str, user: User | None, **context):
    return templates.TemplateResponse(
        request, template, {
            "user": user,
            "is_admin": auth.is_admin(user),
            "google_oauth_enabled": config.GOOGLE_OAUTH_ENABLED,
            "google_client_id": config.GOOGLE_CLIENT_ID,
            "user_initials": _compute_initials(user.display_name if user else ""),
            "current_year": datetime.now().year,
            **context,
        }
    )


# ----------------------------------------------------------------------------
# public pages
# ----------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def landing(request: Request, user: User | None = Depends(auth.get_current_user)):
    return render(request, "landing.html", user)


@app.get("/about", response_class=HTMLResponse)
def about(request: Request, user: User | None = Depends(auth.get_current_user)):
    engine = inference.get_engine()
    measured_metrics = engine.model_cfg["measured_metrics"]
    test_set_size = sum(m.get("support", 0) for m in engine.class_metrics.values())
    preprocessing_steps_info = [
        config.PREPROCESSING_STEP_INFO[step] for step in engine.model_cfg["preprocessing_steps"]
    ]
    return render(
        request, "about.html", user,
        model_label=engine.model_cfg["label"],
        measured_metrics=measured_metrics,
        stage_label=config.STAGE_LABELS.get(measured_metrics["stage"], measured_metrics["stage"]),
        test_set_size=test_set_size,
        preprocessing_steps_info=preprocessing_steps_info,
        class_full_names=config.CLASS_FULL_NAMES,
        class_metrics=engine.class_metrics,
        class_accent_colors=config.CLASS_ACCENT_COLORS,
    )


# ----------------------------------------------------------------------------
# auth
# ----------------------------------------------------------------------------
@app.get("/signup", response_class=HTMLResponse)
def signup_form(request: Request, user: User | None = Depends(auth.get_current_user)):
    if user:
        return RedirectResponse("/", status_code=303)
    return render(request, "signup.html", None)


@app.post("/signup")
def signup_submit(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
    display_name: str = Form(""),
    db: Session = Depends(get_db),
):
    existing = db.query(User).filter(User.email == email).first()
    if existing:
        return render(request, "signup.html", None, error="An account with that email already exists.")
    if len(password) < 8:
        return render(request, "signup.html", None, error="Password must be at least 8 characters.")

    user = User(email=email, password_hash=auth.hash_password(password), display_name=display_name or email)
    db.add(user)
    db.commit()

    response = RedirectResponse("/", status_code=303)
    token = auth.create_session_token(user.id)
    response.set_cookie(config.SESSION_COOKIE_NAME, token, httponly=True, samesite="lax",
                         max_age=auth.SESSION_MAX_AGE_SECONDS)
    return response


_GOOGLE_ERROR_MESSAGES = {
    "no_google_account": "No account found for that Google sign-in. Please sign up first.",
    "google_failed": "Google sign-in failed. Please try again, or use email/password.",
}


@app.get("/login", response_class=HTMLResponse)
def login_form(request: Request, user: User | None = Depends(auth.get_current_user), error: str = ""):
    if user:
        return RedirectResponse("/", status_code=303)
    return render(request, "login.html", None, error=_GOOGLE_ERROR_MESSAGES.get(error, ""))


@app.post("/login")
def login_submit(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_db),
):
    user = db.query(User).filter(User.email == email).first()
    if not user or not auth.verify_password(password, user.password_hash):
        return render(request, "login.html", None, error="Incorrect email or password.")

    response = RedirectResponse("/", status_code=303)
    token = auth.create_session_token(user.id)
    response.set_cookie(config.SESSION_COOKIE_NAME, token, httponly=True, samesite="lax",
                         max_age=auth.SESSION_MAX_AGE_SECONDS)
    return response


@app.post("/logout")
def logout():
    response = RedirectResponse("/", status_code=303)
    response.delete_cookie(config.SESSION_COOKIE_NAME)
    return response


# ----------------------------------------------------------------------------
# profile
# ----------------------------------------------------------------------------
_PROFILE_MESSAGES = {
    "name_updated": ("success", "Your name has been updated."),
    "name_empty": ("error", "Name can't be empty."),
    "password_changed": ("success", "Your password has been changed."),
    "wrong_password": ("error", "Current password is incorrect."),
    "password_too_short": ("error", "New password must be at least 8 characters."),
    "password_mismatch": ("error", "New password and confirmation don't match."),
    "delete_mismatch": ("error", "Email didn't match -- account not deleted."),
}


@app.get("/profile", response_class=HTMLResponse)
def profile_page(request: Request, user: User = Depends(auth.require_user), msg: str = ""):
    kind, text = _PROFILE_MESSAGES.get(msg, (None, ""))
    return render(request, "profile.html", user, message=text, message_kind=kind)


@app.post("/profile/edit")
def profile_edit(
    display_name: str = Form(...),
    user: User = Depends(auth.require_user),
    db: Session = Depends(get_db),
):
    display_name = display_name.strip()
    if not display_name:
        return RedirectResponse("/profile?msg=name_empty", status_code=303)
    user.display_name = display_name
    db.commit()
    return RedirectResponse("/profile?msg=name_updated", status_code=303)


@app.post("/profile/change-password")
def profile_change_password(
    current_password: str = Form(...),
    new_password: str = Form(...),
    confirm_password: str = Form(...),
    user: User = Depends(auth.require_user),
    db: Session = Depends(get_db),
):
    if not auth.verify_password(current_password, user.password_hash):
        return RedirectResponse("/profile?msg=wrong_password", status_code=303)
    if len(new_password) < 8:
        return RedirectResponse("/profile?msg=password_too_short", status_code=303)
    if new_password != confirm_password:
        return RedirectResponse("/profile?msg=password_mismatch", status_code=303)
    user.password_hash = auth.hash_password(new_password)
    db.commit()
    return RedirectResponse("/profile?msg=password_changed", status_code=303)


@app.post("/profile/delete")
def profile_delete(
    confirm_email: str = Form(...),
    user: User = Depends(auth.require_user),
    db: Session = Depends(get_db),
):
    if confirm_email.strip().lower() != user.email.lower():
        return RedirectResponse("/profile?msg=delete_mismatch", status_code=303)

    # Remove this user's uploaded images/Grad-CAM overlays from disk -- not
    # just the database rows -- so deletion doesn't leave orphaned files.
    user_upload_dir = config.UPLOADS_DIR / user.id
    if user_upload_dir.exists():
        shutil.rmtree(user_upload_dir, ignore_errors=True)

    db.delete(user)  # cascades to this user's Scan rows (models.py relationship)
    db.commit()

    response = RedirectResponse("/", status_code=303)
    response.delete_cookie(config.SESSION_COOKIE_NAME)
    return response


@app.post("/auth/google/callback")
async def google_callback(
    request: Request,
    credential: str = Form(...),
    state: str = Form("login"),
    g_csrf_token: str = Form(""),
    db: Session = Depends(get_db),
):
    """Receives the POST Google's "Sign in with Google" button sends directly
    to this URL (see login.html / signup.html data-login_uri). 'state' tells
    us which button was clicked -- login or signup -- since both post here."""
    # Google's documented double-submit CSRF check: the token in the POST body
    # must match the one Google's own script set as a cookie on this page --
    # proves the request really came from JS running on our own site.
    if not g_csrf_token or g_csrf_token != request.cookies.get("g_csrf_token", ""):
        return RedirectResponse("/login?error=google_failed", status_code=303)

    idinfo = google_auth.verify_google_credential(credential)
    if not idinfo or not idinfo.get("email_verified"):
        return RedirectResponse("/login?error=google_failed", status_code=303)

    email = idinfo["email"]
    name = idinfo.get("name") or email
    existing = db.query(User).filter(User.email == email).first()

    if state == "signup":
        if not existing:
            # Random, never-shown password -- this account can only ever be
            # reached via Google sign-in, not email/password login.
            existing = User(
                email=email,
                password_hash=auth.hash_password(secrets.token_urlsafe(32)),
                display_name=name,
            )
            db.add(existing)
            db.commit()
        user = existing
    else:  # state == "login" -- per the explicit requirement, never auto-create here
        if not existing:
            return RedirectResponse("/login?error=no_google_account", status_code=303)
        user = existing

    response = RedirectResponse("/", status_code=303)
    token = auth.create_session_token(user.id)
    response.set_cookie(config.SESSION_COOKIE_NAME, token, httponly=True, samesite="lax",
                         max_age=auth.SESSION_MAX_AGE_SECONDS)
    return response


# ----------------------------------------------------------------------------
# dashboard / history
# ----------------------------------------------------------------------------
@app.get("/dashboard", response_class=HTMLResponse)
def dashboard(request: Request, user: User = Depends(auth.require_user), db: Session = Depends(get_db)):
    recent_scans = (
        db.query(Scan).filter(Scan.user_id == user.id)
        .order_by(Scan.created_at.desc()).limit(6).all()
    )
    all_scans = db.query(Scan).filter(Scan.user_id == user.id).all()
    total_scans = len(all_scans)

    class_counts: dict[str, int] = {}
    confidence_sum = 0.0
    confirmed_count = 0
    needs_review_count = 0
    for scan in all_scans:
        class_counts[scan.predicted_class] = class_counts.get(scan.predicted_class, 0) + 1
        confidence_sum += scan.confidence
        if scan.is_likely_non_fundus or scan.is_low_confidence:
            needs_review_count += 1
        else:
            confirmed_count += 1

    avg_confidence_pct = round((confidence_sum / total_scans) * 100, 1) if total_scans else 0.0
    max_class_count = max(class_counts.values()) if class_counts else 0

    return render(
        request, "dashboard.html", user,
        recent_scans=recent_scans, total_scans=total_scans,
        class_counts=class_counts, class_full_names=config.CLASS_FULL_NAMES,
        avg_confidence_pct=avg_confidence_pct, confirmed_count=confirmed_count,
        needs_review_count=needs_review_count, max_class_count=max_class_count,
    )


def _parse_date(value: str):
    if not value:
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError:
        return None


@app.get("/history", response_class=HTMLResponse)
def history(
    request: Request,
    user: User = Depends(auth.require_user),
    db: Session = Depends(get_db),
    page: int = 1,
    predicted_class: str = "",
    flag: str = "",
    date_from: str = "",
    date_to: str = "",
):
    query = db.query(Scan).filter(Scan.user_id == user.id)

    if predicted_class in config.CLASS_FULL_NAMES:
        query = query.filter(Scan.predicted_class == predicted_class)

    if flag == "low_confidence":
        query = query.filter(Scan.is_low_confidence == True)  # noqa: E712
    elif flag == "non_fundus":
        query = query.filter(Scan.is_likely_non_fundus == True)  # noqa: E712

    parsed_from = _parse_date(date_from)
    if parsed_from:
        query = query.filter(Scan.created_at >= datetime.combine(parsed_from, datetime.min.time()))

    parsed_to = _parse_date(date_to)
    if parsed_to:
        query = query.filter(Scan.created_at <= datetime.combine(parsed_to, datetime.max.time()))

    total_count = query.count()
    # Mutually exclusive, same priority order as the status badge in history.html:
    # non-fundus flag wins over low-confidence when a scan is both.
    non_fundus_count = query.filter(Scan.is_likely_non_fundus == True).count()  # noqa: E712
    low_confidence_count = query.filter(
        Scan.is_likely_non_fundus == False, Scan.is_low_confidence == True  # noqa: E712
    ).count()
    confirmed_count = query.filter(
        Scan.is_likely_non_fundus == False, Scan.is_low_confidence == False  # noqa: E712
    ).count()
    page_size = config.HISTORY_PAGE_SIZE
    total_pages = max(1, math.ceil(total_count / page_size))
    page = max(1, min(page, total_pages))
    offset = (page - 1) * page_size

    scans = query.order_by(Scan.created_at.desc()).offset(offset).limit(page_size).all()

    # Query string (without 'page') so pagination links preserve active filters.
    filter_params = {}
    if predicted_class:
        filter_params["predicted_class"] = predicted_class
    if flag:
        filter_params["flag"] = flag
    if date_from:
        filter_params["date_from"] = date_from
    if date_to:
        filter_params["date_to"] = date_to
    filter_qs = urlencode(filter_params)

    return render(
        request, "history.html", user,
        scans=scans, class_full_names=config.CLASS_FULL_NAMES,
        page=page, total_pages=total_pages, total_count=total_count, filter_qs=filter_qs,
        selected_class=predicted_class, selected_flag=flag, date_from=date_from, date_to=date_to,
        confirmed_count=confirmed_count, low_confidence_count=low_confidence_count,
        non_fundus_count=non_fundus_count,
    )


# ----------------------------------------------------------------------------
# scan upload + result
# ----------------------------------------------------------------------------
@app.get("/scan/new", response_class=HTMLResponse)
def scan_new_form(request: Request, user: User = Depends(auth.require_user)):
    return render(request, "scan_new.html", user)


@app.post("/scan/new")
async def scan_new_submit(
    request: Request,
    image: UploadFile = File(...),
    user: User = Depends(auth.require_user),
    db: Session = Depends(get_db),
):
    if image.content_type not in ALLOWED_CONTENT_TYPES:
        return render(request, "scan_new.html", user, error="Please upload a JPEG, PNG, WEBP, or BMP image.")

    file_bytes = await image.read()
    if len(file_bytes) > MAX_UPLOAD_BYTES:
        return render(request, "scan_new.html", user, error="Image is too large (max 10MB).")

    # Confirm it's actually a decodable image before we run it through the model --
    # cheap check, avoids a confusing crash on a renamed non-image file.
    try:
        from PIL import Image as PILImage
        PILImage.open(__import__("io").BytesIO(file_bytes)).verify()
    except Exception:
        return render(request, "scan_new.html", user, error="That file doesn't look like a valid image.")

    engine = inference.get_engine()
    try:
        result = engine.predict(file_bytes)
    except Exception as exc:
        return render(request, "scan_new.html", user, error=f"Prediction failed: {exc}")

    scan_id = str(uuid.uuid4())
    scan_dir = config.UPLOADS_DIR / user.id
    scan_dir.mkdir(parents=True, exist_ok=True)

    original_ext = Path(image.filename or "upload.jpg").suffix or ".jpg"
    original_path = scan_dir / f"{scan_id}_original{original_ext}"
    original_path.write_bytes(file_bytes)

    gradcam_path = scan_dir / f"{scan_id}_gradcam.png"
    import base64 as _b64
    gradcam_path.write_bytes(_b64.b64decode(result.gradcam_image_b64))

    scan = Scan(
        id=scan_id,
        user_id=user.id,
        original_image_path=str(original_path),
        gradcam_image_path=str(gradcam_path),
        predicted_class=result.predicted_class,
        confidence=result.confidence,
        class_probabilities_json=json.dumps(result.class_probabilities),
        is_low_confidence=result.is_low_confidence,
        is_likely_non_fundus=result.is_likely_non_fundus,
        ood_score=result.ood_score,
        model_checkpoint_used=result.model_key,
    )
    db.add(scan)
    db.commit()

    return RedirectResponse(f"/scan/{scan_id}", status_code=303)


@app.get("/scan/{scan_id}", response_class=HTMLResponse)
def scan_detail(scan_id: str, request: Request, user: User = Depends(auth.require_user), db: Session = Depends(get_db)):
    scan = db.query(Scan).filter(Scan.id == scan_id, Scan.user_id == user.id).first()
    if not scan:
        raise HTTPException(status_code=404, detail="Scan not found")

    engine = inference.get_engine()
    return render(
        request, "scan_detail.html", user,
        scan=scan,
        class_full_names=config.CLASS_FULL_NAMES,
        class_metrics=engine.class_metrics.get(scan.predicted_class, {}),
        class_description=config.CLASS_DESCRIPTIONS.get(scan.predicted_class),
        model_label=engine.model_cfg["label"],
        ood_threshold=engine.ood_threshold,
    )


def _upload_filename(path: str) -> str:
    return path.split("/")[-1].split("\\")[-1]


@app.get("/scan/{scan_id}/report.pdf")
def scan_report(scan_id: str, user: User = Depends(auth.require_user), db: Session = Depends(get_db)):
    scan = db.query(Scan).filter(Scan.id == scan_id, Scan.user_id == user.id).first()
    if not scan:
        raise HTTPException(status_code=404, detail="Scan not found")

    engine = inference.get_engine()
    pdf_bytes = report.build_scan_report_pdf(
        scan=scan,
        class_full_names=config.CLASS_FULL_NAMES,
        class_metrics=engine.class_metrics.get(scan.predicted_class, {}),
        class_description=config.CLASS_DESCRIPTIONS.get(scan.predicted_class),
        model_label=engine.model_cfg["label"],
        original_path=config.UPLOADS_DIR / scan.user_id / _upload_filename(scan.original_image_path),
        gradcam_path=config.UPLOADS_DIR / scan.user_id / _upload_filename(scan.gradcam_image_path),
    )
    from fastapi.responses import Response
    filename = f"scan-report-{scan.created_at.strftime('%Y%m%d-%H%M')}.pdf"
    return Response(
        content=pdf_bytes, media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/scan/{scan_id}/delete")
def scan_delete(
    scan_id: str,
    next: str = Form("/history"),
    user: User = Depends(auth.require_user),
    db: Session = Depends(get_db),
):
    scan = db.query(Scan).filter(Scan.id == scan_id, Scan.user_id == user.id).first()
    if not scan:
        raise HTTPException(status_code=404, detail="Scan not found")

    # Remove the image files from disk too, not just the database row.
    for path_str in (scan.original_image_path, scan.gradcam_image_path):
        if path_str:
            Path(path_str).unlink(missing_ok=True)

    db.delete(scan)
    db.commit()

    # 'next' preserves whatever filter/page the user was looking at when they
    # deleted the row -- falls back to a plain /history if it's ever missing
    # or looks unsafe.
    if not next.startswith("/history"):
        next = "/history"
    return RedirectResponse(next, status_code=303)


@app.post("/scan/{scan_id}/notes")
def scan_update_notes(
    scan_id: str, notes: str = Form(""),
    user: User = Depends(auth.require_user), db: Session = Depends(get_db),
):
    scan = db.query(Scan).filter(Scan.id == scan_id, Scan.user_id == user.id).first()
    if not scan:
        raise HTTPException(status_code=404, detail="Scan not found")
    scan.notes = notes
    db.commit()
    return RedirectResponse(f"/scan/{scan_id}", status_code=303)


# ----------------------------------------------------------------------------
# admin -- database viewer + model performance monitoring + user management,
# only reachable by accounts in config.ADMIN_EMAILS
# ----------------------------------------------------------------------------
def _compute_model_performance(scans: list[Scan]) -> list[dict]:
    """Real usage stats per deployed model checkpoint, aggregated from actual
    scan rows -- distinct from config.CLASS_METRICS, which is the static
    held-out-test-set precision/recall/F1 shown on the About page. Non-fundus-
    flagged scans are excluded from the per-class breakdown (their predicted_class
    isn't a meaningful disease call), same rule already used on the dashboard."""
    by_model: dict[str, list[Scan]] = {}
    for scan in scans:
        by_model.setdefault(scan.model_checkpoint_used, []).append(scan)

    performance = []
    for model_key, model_scans in by_model.items():
        total = len(model_scans)
        confidence_sum = sum(s.confidence for s in model_scans)
        non_fundus_count = sum(1 for s in model_scans if s.is_likely_non_fundus)
        low_confidence_count = sum(
            1 for s in model_scans if s.is_low_confidence and not s.is_likely_non_fundus
        )

        class_counts: dict[str, int] = {}
        for s in model_scans:
            if not s.is_likely_non_fundus:
                class_counts[s.predicted_class] = class_counts.get(s.predicted_class, 0) + 1

        performance.append({
            "model_key": model_key,
            "model_label": config.MODEL_REGISTRY.get(model_key, {}).get("label", model_key),
            "total": total,
            "avg_confidence_pct": round((confidence_sum / total) * 100, 1) if total else 0.0,
            "non_fundus_count": non_fundus_count,
            "non_fundus_pct": round((non_fundus_count / total) * 100, 1) if total else 0.0,
            "low_confidence_count": low_confidence_count,
            "low_confidence_pct": round((low_confidence_count / total) * 100, 1) if total else 0.0,
            "class_counts": class_counts,
            "max_class_count": max(class_counts.values()) if class_counts else 0,
        })
    performance.sort(key=lambda p: p["total"], reverse=True)
    return performance


@app.get("/admin", response_class=HTMLResponse)
def admin_home(request: Request, user: User = Depends(auth.require_admin), db: Session = Depends(get_db)):
    users = db.query(User).order_by(User.created_at).all()
    scans = db.query(Scan).order_by(Scan.created_at.desc()).all()

    user_scan_counts: dict[str, int] = {}
    user_emails: dict[str, str] = {}
    for u in users:
        user_emails[u.id] = u.email
    for s in scans:
        user_scan_counts[s.user_id] = user_scan_counts.get(s.user_id, 0) + 1

    return render(
        request, "admin.html", user,
        users=users, scans=scans,
        user_scan_counts=user_scan_counts, user_emails=user_emails,
        model_performance=_compute_model_performance(scans),
        class_full_names=config.CLASS_FULL_NAMES,
        class_accent_colors=config.CLASS_ACCENT_COLORS,
    )


@app.post("/admin/users/{user_id}/delete")
def admin_delete_user(
    user_id: str, admin_user: User = Depends(auth.require_admin), db: Session = Depends(get_db)
):
    if user_id == admin_user.id:
        raise HTTPException(status_code=400, detail="Cannot delete your own account")
    target = db.query(User).filter(User.id == user_id).first()
    if not target:
        raise HTTPException(status_code=404, detail="User not found")

    db.delete(target)  # cascades to their scans -- see models.py User.scans
    db.commit()

    upload_dir = config.UPLOADS_DIR / user_id
    if upload_dir.exists():
        shutil.rmtree(upload_dir, ignore_errors=True)

    return RedirectResponse("/admin", status_code=303)


@app.get("/uploads/{user_id}/{filename}")
def serve_upload(user_id: str, filename: str, user: User = Depends(auth.require_user)):
    """Serves a user's own uploaded/Grad-CAM images. Deliberately checks the
    requesting user matches the path -- so User A can never load User B's scan
    images just by guessing a filename."""
    if user_id != user.id:
        raise HTTPException(status_code=403, detail="Forbidden")
    path = config.UPLOADS_DIR / user_id / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Not found")
    from fastapi.responses import FileResponse
    return FileResponse(str(path))
