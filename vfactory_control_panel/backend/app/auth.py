"""HTTP Basic authentication for the control panel.

Behaviour:
- When `PANEL_USERNAME` is set (non-empty), every route protected by
  `get_current_user` requires HTTP Basic credentials matching
  `PANEL_USERNAME` / `PANEL_PASSWORD`.
- When `PANEL_USERNAME` is unset (None or empty string), `get_current_user`
  returns the placeholder `"dev"` without checking credentials. This is
  the dev-mode off switch — suitable for localhost development only.

Only `/api/*` routers are gated (wired in `main.py` via
`include_router(..., dependencies=[Depends(get_current_user)])`).
`/`, `/health`, `/docs`, `/redoc`, `/openapi.json`, and
`/static/characters/*` stay open.

Credential comparison uses `secrets.compare_digest` on UTF-8 bytes to
prevent timing attacks. Basic auth over plain HTTP leaks credentials on
the wire; this panel is intended for localhost + SSH-tunnel use only.
"""
import secrets
from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBasic, HTTPBasicCredentials

from .config import settings

# auto_error=False lets the dev-mode off switch run before any 401 is
# raised. With auto_error=True, FastAPI would reject missing credentials
# inside the HTTPBasic dependency itself, bypassing our "username unset"
# check.
_security = HTTPBasic(auto_error=False)

_WWW_AUTHENTICATE = 'Basic realm="vFactory Control Panel"'


def get_current_user(
    credentials: Optional[HTTPBasicCredentials] = Depends(_security),
) -> str:
    """Validate HTTP Basic credentials against PANEL_USERNAME / PANEL_PASSWORD.

    Returns the authenticated username string on success; raises 401
    otherwise. When PANEL_USERNAME is unset or empty, auth is skipped
    and ``"dev"`` is returned.
    """
    expected_user = settings.panel_username or ""
    expected_pass = settings.panel_password or ""

    # Dev-mode off switch: no username configured → allow all.
    if not expected_user:
        return "dev"

    # Missing credentials → 401 with WWW-Authenticate so the browser
    # prompts for credentials.
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
            headers={"WWW-Authenticate": _WWW_AUTHENTICATE},
        )

    # Constant-time comparison on bytes. secrets.compare_digest avoids
    # early-return timing leaks that plain `==` would expose.
    user_ok = secrets.compare_digest(
        credentials.username.encode("utf-8"),
        expected_user.encode("utf-8"),
    )
    pass_ok = secrets.compare_digest(
        credentials.password.encode("utf-8"),
        expected_pass.encode("utf-8"),
    )

    if not (user_ok and pass_ok):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials",
            headers={"WWW-Authenticate": _WWW_AUTHENTICATE},
        )

    return credentials.username
