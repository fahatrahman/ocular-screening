"""
Verifies a Google Identity Services ID token server-side (the "Sign in with
Google" button flow). Only needs the Client ID -- no client secret involved,
since this isn't the server-to-server authorization-code exchange, it's a
signed JWT ("credential") that Google's button POSTs directly to our
callback route, which we verify against Google's public keys.
"""
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token as google_id_token

from . import config

_VALID_ISSUERS = {"accounts.google.com", "https://accounts.google.com"}


def verify_google_credential(credential: str) -> dict | None:
    """Verifies signature, expiry, and audience (Client ID) of the ID token.
    Returns the token payload (email, email_verified, name, ...) if valid,
    or None if the token is missing, expired, forged, or issued for a
    different app entirely."""
    if not credential or not config.GOOGLE_CLIENT_ID:
        return None
    try:
        idinfo = google_id_token.verify_oauth2_token(
            credential, google_requests.Request(), config.GOOGLE_CLIENT_ID
        )
    except ValueError:
        # forged/expired/wrong-audience token -- verify_oauth2_token's
        # documented failure mode.
        return None
    except Exception:
        # Anything else (e.g. a network error fetching Google's public keys)
        # should also fail closed -- never let a verification hiccup crash
        # the login request with a raw 500.
        return None
    if idinfo.get("iss") not in _VALID_ISSUERS:
        return None
    return idinfo
