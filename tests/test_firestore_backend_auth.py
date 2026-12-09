from __future__ import annotations

import base64
import io
import json
import time
from urllib.error import HTTPError

import pytest

from javelin_tracker import firestore
from javelin_tracker.firestore import get_store


def _jwt(uid: str = "backend-uid", exp: int | None = None) -> str:
    def part(payload: dict) -> str:
        raw = json.dumps(payload, separators=(",", ":")).encode()
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()

    body = {"user_id": uid, "sub": uid, "exp": exp or int(time.time()) + 3600}
    return f"{part({'alg': 'none'})}.{part(body)}.sig"


def test_get_store_requires_complete_backend_credentials(monkeypatch):
    firestore._store.cache_clear()
    monkeypatch.setenv("FIREBASE_PROJECT_ID", "demo")
    monkeypatch.delenv("FIRESTORE_EMULATOR_HOST", raising=False)
    monkeypatch.setenv("FIREBASE_API_KEY", "key")
    monkeypatch.setenv("FIREBASE_BACKEND_EMAIL", "backend@example.com")
    monkeypatch.delenv("FIREBASE_BACKEND_PASSWORD", raising=False)
    with pytest.raises(firestore.FirestoreError, match="together"):
        get_store()


def test_api_key_without_backend_password_credentials_uses_adc(monkeypatch):
    firestore._store.cache_clear()
    monkeypatch.setenv("FIREBASE_PROJECT_ID", "demo")
    monkeypatch.setenv("FIREBASE_API_KEY", "key")
    monkeypatch.delenv("FIRESTORE_EMULATOR_HOST", raising=False)
    monkeypatch.delenv("FIREBASE_BACKEND_EMAIL", raising=False)
    monkeypatch.delenv("FIREBASE_BACKEND_PASSWORD", raising=False)
    monkeypatch.setattr(firestore.Firestore, "_adc_token", lambda self: "adc-token")

    assert get_store()._bearer() == "adc-token"


def test_bearer_uses_firebase_password_instead_of_adc(monkeypatch):
    firestore._store.cache_clear()
    monkeypatch.setenv("FIREBASE_PROJECT_ID", "demo")
    monkeypatch.delenv("FIRESTORE_EMULATOR_HOST", raising=False)
    monkeypatch.setenv("FIREBASE_API_KEY", "key")
    monkeypatch.setenv("FIREBASE_BACKEND_EMAIL", "backend@example.com")
    monkeypatch.setenv("FIREBASE_BACKEND_PASSWORD", "secret")
    monkeypatch.delenv("FIREBASE_AUTH_EMULATOR_HOST", raising=False)

    jwt_token = _jwt()
    calls = []

    def fake_request(url, method, data=None, bearer=None):
        calls.append(url)
        if "signInWithPassword" in url:
            return {"idToken": jwt_token, "localId": "backend-uid", "expiresIn": "3600"}
        raise AssertionError(f"unexpected request {url}")

    monkeypatch.setattr(firestore, "_request", fake_request)
    monkeypatch.setattr(
        firestore.google.auth,
        "default",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("ADC should not run")),
    )

    db = get_store()
    assert db._bearer() == jwt_token
    assert db._local_id == "backend-uid"
    assert any("signInWithPassword" in url for url in calls)


def test_firebase_transaction_retries_with_document_preconditions(monkeypatch):
    db = firestore.Firestore("demo", "key", "backend@example.com", "secret")
    path = "accounts/new-user"
    guard = "accounts/guard"
    read_time = "2026-12-09T06:00:00.000Z"
    attempts = []

    def fake_call(endpoint, method="POST", data=None):
        if endpoint == ":batchGet":
            assert data == {"documents": [db._name(path)]}
            return [{"missing": db._name(path), "readTime": read_time}]
        if endpoint == "/kinemathx/backend:runQuery":
            assert data == {
                "structuredQuery": {"from": [{"collectionId": "accounts"}]},
                "readTime": read_time,
            }
            return [{"document": {"name": db._name(guard), "updateTime": read_time}}]
        assert endpoint == ":commit"
        assert data == {"writes": [
            {
                "update": {"name": db._name(path), "fields": {"name": {"stringValue": "Coach"}}},
                "currentDocument": {"exists": False},
            },
            {"verify": db._name(guard), "currentDocument": {"updateTime": read_time}},
        ]}
        attempts.append(data)
        if len(attempts) == 1:
            raise firestore.FirestoreError("Document was modified", "FAILED_PRECONDITION")

    def create(tx):
        assert tx.get(path) is None
        assert tx.list("accounts") == [{}]
        tx.set(path, {"name": "Coach"})
        return "created"

    monkeypatch.setattr(db, "_call", fake_call)
    monkeypatch.setattr(firestore, "sleep", lambda _: None)
    assert db.atomic(create) == "created"
    assert len(attempts) == 2


def test_request_extracts_permission_error_from_streaming_response(monkeypatch):
    def forbidden(request, timeout):
        body = io.BytesIO(b'[{"error":{"status":"PERMISSION_DENIED","message":"Missing permissions."}}]')
        raise HTTPError(request.full_url, 403, "Forbidden", {}, body)

    monkeypatch.setattr(firestore, "urlopen", forbidden)
    with pytest.raises(firestore.FirestoreError) as err:
        firestore._request("https://firestore.googleapis.com/v1/documents:runQuery", "POST", {})
    assert err.value.code == "PERMISSION_DENIED"
    assert err.value.reason == "Missing permissions."
