"""Shared-password UI auth with an HMAC-signed session cookie.

Same scheme as the other elytron web apps (e.g. the focus server).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import secrets
import time

from fastapi import HTTPException, Request

log = logging.getLogger(__name__)

SESSION_COOKIE = "mothracams_session"
SESSION_TTL_S = 7 * 86400


class UIAuth:
    def __init__(self, password: str, secret: str):
        self.password = password or None
        if not secret:
            secret = secrets.token_hex(32)
            if self.password:
                log.warning(
                    "MOTHRACAMS_UI_SECRET not set: sessions won't survive a restart"
                )
        self.secret = secret.encode()

    @property
    def enabled(self) -> bool:
        return self.password is not None

    def _sign(self, payload: bytes) -> str:
        return hmac.new(self.secret, payload, hashlib.sha256).hexdigest()

    def make_token(self) -> str:
        payload = base64.urlsafe_b64encode(
            json.dumps({"exp": time.time() + SESSION_TTL_S}).encode()
        ).decode()
        return f"{payload}.{self._sign(payload.encode())}"

    def verify(self, token: str | None) -> bool:
        if not token or "." not in token:
            return False
        payload, sig = token.rsplit(".", 1)
        if not hmac.compare_digest(sig, self._sign(payload.encode())):
            return False
        try:
            data = json.loads(base64.urlsafe_b64decode(payload))
        except Exception:  # noqa: BLE001
            return False
        return data.get("exp", 0) >= time.time()

    def check_password(self, candidate: str) -> bool:
        return self.password is not None and hmac.compare_digest(
            candidate, self.password
        )

    def require(self, request: Request) -> None:
        if not self.enabled or self.verify(request.cookies.get(SESSION_COOKIE)):
            return
        raise HTTPException(status_code=401, detail="Not signed in")
