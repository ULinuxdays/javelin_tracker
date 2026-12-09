"""Firestore persistence for the Flask server and CLI."""

from __future__ import annotations

import base64
import json
import os
from contextlib import suppress
from functools import lru_cache
from threading import Lock
from time import sleep, time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

import google.auth
from google.auth import jwt
from google.auth.exceptions import GoogleAuthError
from google.auth.transport.requests import Request as GoogleAuthRequest


class FirestoreError(RuntimeError):
    def __init__(self, message: str, code: str = "UNKNOWN", *, reason: str = ""):
        super().__init__(message)
        self.code = code
        self.reason = reason


def _request(url, method, data=None, token=None):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    body = json.dumps(data, allow_nan=False).encode() if data is not None else None
    try:
        with urlopen(Request(url, data=body, headers=headers, method=method), timeout=30) as response:
            raw = response.read()
    except HTTPError as exc:
        try:
            payload = json.load(exc)
            # Streaming endpoints can return the error inside a JSON array.
            responses = payload if isinstance(payload, list) else [payload]
            detail = next((row["error"] for row in responses if isinstance(row, dict) and "error" in row), {})
            code = detail.get("status", str(exc.code))
            reason = detail.get("message", "").split(" : ", 1)[0]
        except (ValueError, AttributeError, TypeError):
            code = str(exc.code)
            reason = ""
        raise FirestoreError(f"Firebase request failed ({code}).", code, reason=reason) from None
    except (URLError, TimeoutError):
        raise FirestoreError("Firebase could not be reached.", "UNAVAILABLE") from None
    return json.loads(raw) if raw else None


def _encode(value):
    if value is None:
        return {"nullValue": None}
    if isinstance(value, bool):
        return {"booleanValue": value}
    if isinstance(value, int):
        return {"integerValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    if isinstance(value, str):
        return {"stringValue": value}
    if isinstance(value, bytes):
        return {"bytesValue": base64.b64encode(value).decode("ascii")}
    if isinstance(value, dict):
        return {"mapValue": {"fields": {str(k): _encode(v) for k, v in value.items()}}}
    if isinstance(value, (list, tuple)):
        # Firestore prohibits directly nested arrays.
        return {"arrayValue": {"values": [
            {"mapValue": {"fields": {"kinemathxNestedArray": _encode(item)}}} if isinstance(item, (list, tuple))
            else _encode(item) for item in value
        ]}}
    raise TypeError(f"Cannot store {type(value).__name__} in Firestore")


def _decode(value):
    kind, data = next(iter(value.items()))
    if kind == "integerValue":
        return int(data)
    if kind == "bytesValue":
        return base64.b64decode(data)
    if kind == "mapValue":
        return _fields(data)
    if kind == "arrayValue":
        decoded = [_decode(item) for item in data.get("values", ())]
        return [item["kinemathxNestedArray"] if isinstance(item, dict) and set(item) == {"kinemathxNestedArray"} else item
                for item in decoded]
    return data


def _fields(document):
    return {key: _decode(value) for key, value in document.get("fields", {}).items()}


class Firestore:
    def __init__(self, project, api_key="", email="", password="", emulator=""):
        self._emulator = emulator
        self._api_key = api_key
        self._email = email
        self._password = password
        self._auth_lock = Lock()
        self._credentials = None
        self._auth_request = None
        self._id_token = None
        self._token_expiry = 0.0
        self._local_id = None
        self._documents = f"projects/{project}/databases/(default)/documents"
        base = f"http://{emulator}" if emulator else "https://firestore.googleapis.com"
        self._url = f"{base}/v1/{self._documents}"

    def _password_configured(self):
        return bool(self._api_key and self._email and self._password)

    def _identity_toolkit_url(self, operation):
        emulator = os.environ.get("FIREBASE_AUTH_EMULATOR_HOST", "").strip()
        base = (
            f"http://{emulator}/identitytoolkit.googleapis.com"
            if emulator
            else "https://identitytoolkit.googleapis.com"
        )
        query = urlencode({"key": self._api_key or "emulator"})
        return f"{base}/v1/accounts:{operation}?{query}"

    def _firebase_id_token(self):
        now = time()
        if self._id_token and now < self._token_expiry - 60:
            return self._id_token
        try:
            payload = _request(
                self._identity_toolkit_url("signInWithPassword"),
                "POST",
                {"email": self._email, "password": self._password, "returnSecureToken": True},
            )
        except FirestoreError as exc:
            if exc.reason in {"INVALID_LOGIN_CREDENTIALS", "INVALID_PASSWORD", "EMAIL_NOT_FOUND", "USER_DISABLED"}:
                raise FirestoreError(
                    "Check FIREBASE_BACKEND_EMAIL and FIREBASE_BACKEND_PASSWORD.",
                    "CONFIGURATION",
                    reason=exc.reason,
                ) from None
            if exc.reason == "OPERATION_NOT_ALLOWED":
                raise FirestoreError(
                    "Enable Email/Password in Firebase Authentication.",
                    "CONFIGURATION",
                    reason=exc.reason,
                ) from None
            raise
        token = payload["idToken"]
        claims = jwt.decode(token, verify=False)
        self._id_token = token
        self._local_id = payload.get("localId") or claims.get("user_id") or claims.get("sub")
        self._token_expiry = float(claims.get("exp") or (now + 3600))
        return token

    def _adc_token(self):
        try:
            if self._credentials is None:
                self._credentials, _ = google.auth.default(
                    scopes=("https://www.googleapis.com/auth/datastore",),
                )
                self._auth_request = GoogleAuthRequest()
            headers = {}
            self._credentials.before_request(self._auth_request, "POST", self._url, headers)
        except GoogleAuthError:
            raise FirestoreError(
                "Firestore requires FIREBASE_BACKEND_EMAIL and FIREBASE_BACKEND_PASSWORD, "
                "the Cloud Run service identity, or a local Firebase emulator.",
                "CONFIGURATION",
            ) from None
        return headers["authorization"].removeprefix("Bearer ")

    def _bearer(self):
        if self._emulator:
            return "owner"
        with self._auth_lock:
            if self._password_configured():
                return self._firebase_id_token()
            return self._adc_token()

    def _call(self, endpoint, method="POST", data=None):
        return _request(self._url + endpoint, method, data, self._bearer())

    def _name(self, path):
        return f"{self._documents}/kinemathx/backend/{path}"

    def get(self, path, *, transaction=None):
        if transaction:
            return self.get_many([path], transaction=transaction)[0]
        try:
            return _fields(self._call("/kinemathx/backend/" + quote(path, safe="/"), "GET"))
        except FirestoreError as exc:
            if exc.code != "NOT_FOUND":
                raise
            return None

    def get_many(self, paths, *, transaction=None):
        names = [self._name(path) for path in paths]
        consistency = {"transaction": transaction} if transaction else {}
        results = self._batch_get(names, **consistency)
        found = {item["found"]["name"]: _fields(item["found"]) for item in results if "found" in item}
        return [found.get(name) for name in names]

    def _batch_get(self, names, **consistency):
        return self._call(":batchGet", data={"documents": names, **consistency})

    def list(self, collection, *, transaction=None, **filters):
        consistency = {"transaction": transaction} if transaction else {}
        rows = self._query(collection, filters, **consistency)
        return [_fields(row["document"]) for row in rows if "document" in row]

    def _query(self, collection, filters, **consistency):
        parent, _, name = collection.rpartition("/")
        path = "/kinemathx/backend" + ("/" + quote(parent, safe="/") if parent else "")
        query = {"from": [{"collectionId": name}]}
        clauses = [
            {"fieldFilter": {"field": {"fieldPath": key}, "op": "EQUAL", "value": _encode(value)}}
            for key, value in filters.items()
        ]
        if len(clauses) == 1:
            query["where"] = clauses[0]
        elif clauses:
            query["where"] = {"compositeFilter": {"op": "AND", "filters": clauses}}
        return self._call(path + ":runQuery", data={"structuredQuery": query, **consistency})

    def commit(self, changes, *, transaction=None, preconditions=None):
        remaining = dict(preconditions or {})
        writes = []
        for path, data in changes.items():
            name = self._name(path)
            if data is None:
                write = {"delete": name}
            else:
                write = {"update": {"name": name, "fields": {key: _encode(value) for key, value in data.items()}}}
            if name in remaining:
                write["currentDocument"] = remaining.pop(name)
            writes.append(write)
        for name, condition in remaining.items():
            writes.append({"verify": name, "currentDocument": condition})
        body = {"writes": writes}
        if transaction:
            body["transaction"] = transaction
        self._call(":commit", data=body)

    def set(self, path, value):
        self.commit({path: value})

    def delete(self, path):
        self.commit({path: None})

    def atomic(self, callback):
        # Firebase ID tokens use the same optimistic commits as the Firebase
        # client SDK. IAM credentials and the emulator support server transactions.
        server_transaction = self._emulator or not self._password_configured()
        for attempt in range(5):
            token = None
            try:
                if server_transaction:
                    token = self._call(":beginTransaction", data={})["transaction"]
                transaction = _Transaction(self, token)
                result = callback(transaction)
                transaction.commit()
                return result
            except Exception as exc:
                if token:
                    with suppress(FirestoreError):
                        self._call(":rollback", data={"transaction": token})
                if not isinstance(exc, FirestoreError) or exc.code != "ABORTED" or attempt == 4:
                    raise
                sleep(0.05 * 2 ** attempt)


class _Transaction:
    def __init__(self, store, token):
        self.store = store
        self.token = token
        self.changes = {}
        self.preconditions = {}
        self.read_time = None

    def _read_options(self):
        if self.token:
            return {"transaction": self.token}
        return {"readTime": self.read_time} if self.read_time else {}

    def _record_version(self, row, document):
        if not self.token:
            self.read_time = self.read_time or row.get("readTime")
            if document is not None:
                self.preconditions[document["name"]] = {"updateTime": document["updateTime"]}
            elif "missing" in row:
                self.preconditions[row["missing"]] = {"exists": False}

    def get(self, path):
        if path in self.changes:
            return self.changes[path]
        [row] = self.store._batch_get([self.store._name(path)], **self._read_options())
        document = row.get("found")
        self._record_version(row, document)
        return _fields(document) if document is not None else None

    def list(self, collection, **filters):
        rows = self.store._query(collection, filters, **self._read_options())
        result = []
        for row in rows:
            document = row.get("document")
            self._record_version(row, document)
            if document is not None:
                result.append(_fields(document))
        return result

    def set(self, path, value):
        self.changes[path] = value

    def delete(self, path):
        self.changes[path] = None

    def commit(self):
        try:
            self.store.commit(self.changes, transaction=self.token, preconditions=self.preconditions)
        except FirestoreError as exc:
            if self.preconditions and exc.code in {"FAILED_PRECONDITION", "ALREADY_EXISTS"}:
                raise FirestoreError("A Firestore document changed during the transaction.", "ABORTED") from exc
            raise


@lru_cache(maxsize=4)
def _store(project, api_key, email, password, emulator):
    return Firestore(project, api_key, email, password, emulator)


def get_store():
    project = os.environ.get("FIREBASE_PROJECT_ID", "").strip()
    emulator = os.environ.get("FIRESTORE_EMULATOR_HOST", "").strip()
    api_key = os.environ.get("FIREBASE_API_KEY", "").strip()
    email = os.environ.get("FIREBASE_BACKEND_EMAIL", "").strip()
    password = os.environ.get("FIREBASE_BACKEND_PASSWORD", "")
    if not project:
        raise FirestoreError("Configure FIREBASE_PROJECT_ID.", "CONFIGURATION")
    if (email or password) and not (api_key and email and password) and not emulator:
        raise FirestoreError(
            "Configure FIREBASE_API_KEY, FIREBASE_BACKEND_EMAIL, and FIREBASE_BACKEND_PASSWORD together.",
            "CONFIGURATION",
        )
    return _store(project, api_key, email, password, emulator)
