"""Verify that the configured Firestore backend account can read and write."""

from __future__ import annotations

import argparse
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv

from javelin_tracker import firestore


ROOT = Path(__file__).resolve().parents[1]


def _rules(uid: str) -> str:
    if not uid:
        raise ValueError("Enter the UID of the dedicated Firebase Authentication user.")
    return f"""rules_version = '2';

service cloud.firestore {{
  match /databases/{{database}}/documents {{
    // Cloud Run IAM bypasses these rules. Local Flask uses this backend UID.
    match /kinemathx/backend/{{document=**}} {{
      allow read, write: if request.auth != null && request.auth.uid == '{uid}';
    }}
  }}
}}
"""


def print_rules(uid: str | None = None) -> None:
    db = firestore.get_store()
    if not uid:
        db._bearer()
        uid = db._local_id
    print(_rules(uid))


def check_firestore() -> None:
    db = firestore.get_store()
    db._bearer()
    key = uuid4().hex
    collection = f"workspaces/deployment-check-{key}/sessions"
    path = f"{collection}/{key}"
    data = {"nonce": key}

    def create_probe(tx):
        if tx.get(path) is not None:
            raise firestore.FirestoreError("The Firestore deployment check found an existing probe.")
        tx.set(path, data)

    try:
        db.atomic(create_probe)
        try:
            if db.get(path) != data or db.list(collection, nonce=key) != [data]:
                raise firestore.FirestoreError("The Firestore deployment check could not read back its probe.")
        finally:
            db.delete(path)
    except firestore.FirestoreError as exc:
        if exc.code not in {"PERMISSION_DENIED", "403"}:
            raise
        if db._local_id:
            raise firestore.FirestoreError(
                "Firestore denied a read, query, or write for the backend account. "
                "Publish these rules in Firebase Console → Firestore Database → Rules:\n"
                f"{_rules(db._local_id)}"
            ) from None
        raise firestore.FirestoreError(
            "Firestore denied the service identity. Check its Cloud Datastore User role in the Firebase project."
        ) from None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="Verify Firestore access with the backend account")
    rules = commands.add_parser("rules", help="Print Firestore rules for the backend UID")
    rules.add_argument("--backend-uid", help="Firebase Authentication UID (signed in from .env if omitted)")
    args = parser.parse_args()
    try:
        load_dotenv(ROOT / ".env", override=False)
        if args.command == "rules":
            print_rules(args.backend_uid)
            return
        check_firestore()
    except (ValueError, OSError, firestore.FirestoreError) as exc:
        parser.exit(1, f"{exc}\n")
    print("Firestore deployment check passed.")


if __name__ == "__main__":
    main()
