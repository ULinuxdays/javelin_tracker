from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path
from threading import RLock
from uuid import uuid4

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class MemoryStore:
    def __init__(self):
        self.docs = {}
        self.lock = RLock()

    def get(self, path):
        with self.lock:
            return deepcopy(self.docs.get(path))

    def get_many(self, paths):
        return [self.get(path) for path in paths]

    def list(self, collection, **filters):
        with self.lock:
            return [
                deepcopy(row) for path, row in self.docs.items()
                if path.rpartition("/")[0] == collection
                and all(row.get(key) == value for key, value in filters.items())
            ]

    def commit(self, changes):
        with self.lock:
            for path, row in changes.items():
                if row is None:
                    self.docs.pop(path, None)
                else:
                    self.docs[path] = deepcopy(row)

    def set(self, path, row):
        self.commit({path: row})

    def delete(self, path):
        self.commit({path: None})

    def atomic(self, callback):
        with self.lock:
            before = deepcopy(self.docs)
            try:
                return callback(self)
            except Exception:
                self.docs = before
                raise


@pytest.fixture(autouse=True)
def firestore_store(monkeypatch):
    from javelin_tracker import firestore

    store = MemoryStore()
    monkeypatch.setattr(firestore, "get_store", lambda: store)
    return store


@pytest.fixture(autouse=True)
def authentication(monkeypatch):
    from javelin_tracker import firebase_auth

    accounts = {}

    def sign_up(email, password):
        if email in accounts:
            raise firebase_auth.AccountError("Account already exists for that email.", "EMAIL_EXISTS")
        identity = {"id": uuid4().hex, "email": email}
        accounts[email] = (identity, password)
        return identity.copy()

    def sign_in(email, password):
        stored = accounts.get(email)
        if stored is None or stored[1] != password:
            raise firebase_auth.AccountError(
                "Check your account type, email, and password.", "INVALID_LOGIN_CREDENTIALS",
            )
        return stored[0].copy()

    monkeypatch.setattr(firebase_auth, "sign_up", sign_up)
    monkeypatch.setattr(firebase_auth, "sign_in", sign_in)
