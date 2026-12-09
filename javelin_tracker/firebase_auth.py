"""Email/password authentication for KinemathX accounts."""

from __future__ import annotations

import os
from urllib.parse import urlencode

from google.auth import jwt

from .firestore import FirestoreError, _request


class AccountError(ValueError):
    """A sign-in or registration error that can be shown in the form."""

    def __init__(self, message: str, code: str):
        super().__init__(message)
        self.code = code


def _authenticate(operation: str, email: str, password: str) -> dict[str, str]:
    emulator = os.environ.get("FIREBASE_AUTH_EMULATOR_HOST", "").strip()
    api_key = os.environ.get("FIREBASE_API_KEY", "").strip()
    if not api_key and not emulator:
        raise FirestoreError("Configure FIREBASE_API_KEY for Firebase Authentication.", "CONFIGURATION")
    base = (
        f"http://{emulator}/identitytoolkit.googleapis.com" if emulator
        else "https://identitytoolkit.googleapis.com"
    )
    query = urlencode({"key": api_key or "emulator"})
    try:
        result = _request(f"{base}/v1/accounts:{operation}?{query}", "POST", {
            "email": email, "password": password, "returnSecureToken": True,
        })
    except FirestoreError as exc:
        errors = {
            "EMAIL_EXISTS": "Account already exists for that email.",
            "INVALID_EMAIL": "Enter a valid email address.",
            "WEAK_PASSWORD": "Choose a password that meets your Firebase password policy.",
            "INVALID_LOGIN_CREDENTIALS": "Check your account type, email, and password.",
            "INVALID_PASSWORD": "Check your account type, email, and password.",
            "EMAIL_NOT_FOUND": "Check your account type, email, and password.",
            "USER_DISABLED": "Check your account type, email, and password.",
            "TOO_MANY_ATTEMPTS_TRY_LATER": "Too many attempts. Try again in a few minutes.",
        }
        if exc.reason in errors:
            raise AccountError(errors[exc.reason], exc.reason) from None
        if exc.reason == "OPERATION_NOT_ALLOWED":
            raise FirestoreError("Enable Email/Password in Firebase Authentication.", "CONFIGURATION") from None
        raise
    claims = jwt.decode(result["idToken"], verify=False)
    if claims.get("aud") != os.environ.get("FIREBASE_PROJECT_ID", "").strip():
        raise FirestoreError("Firebase Authentication and Firestore must use the same project.", "CONFIGURATION")
    return {"id": result["localId"], "email": result["email"].lower()}


def sign_in(email: str, password: str) -> dict[str, str]:
    return _authenticate("signInWithPassword", email, password)


def sign_up(email: str, password: str) -> dict[str, str]:
    return _authenticate("signUp", email, password)
