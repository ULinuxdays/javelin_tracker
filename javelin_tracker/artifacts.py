"""Store files in Firestore as immutable chunks with a published manifest."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from . import firestore

CHUNK_BYTES = 512 * 1024
CHUNKS_PER_WRITE = 8


def _manifest(name: str) -> str:
    return f"artifacts/{sha256(name.encode()).hexdigest()}"


def save(name: str, source: Path) -> None:
    db = firestore.get_store()
    version = f"artifactUploads/{uuid4().hex}/chunks"
    pending = {}
    count = 0
    with source.open("rb") as stream:
        while chunk := stream.read(CHUNK_BYTES):
            pending[f"{version}/{count:08d}"] = {"index": count, "data": chunk}
            count += 1
            if len(pending) == CHUNKS_PER_WRITE:
                db.commit(pending)
                pending.clear()
    if pending:
        db.commit(pending)
    db.set(_manifest(name), {"name": name, "version": version, "count": count})


def _chunks(db, manifest):
    for start in range(0, manifest["count"], CHUNKS_PER_WRITE):
        end = min(start + CHUNKS_PER_WRITE, manifest["count"])
        paths = [f"{manifest['version']}/{index:08d}" for index in range(start, end)]
        for row in db.get_many(paths):
            if row is None:
                raise firestore.FirestoreError("An uploaded file is missing part of its data.")
            yield row["data"]


def read(name: str) -> bytes | None:
    db = firestore.get_store()
    manifest = db.get(_manifest(name))
    return b"".join(_chunks(db, manifest)) if manifest else None


def materialize(name: str, target: Path) -> bool:
    db = firestore.get_store()
    manifest = db.get(_manifest(name))
    if not manifest:
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            for chunk in _chunks(db, manifest):
                stream.write(chunk)
            stream.close()
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)
    return True
