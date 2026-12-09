"""Store coach profiles, requests to join a roster, and decisions."""

from __future__ import annotations

from secrets import randbits
import re

from .. import firestore, storage


PROFILE_LIMITS = {
    "display_name": 120,
    "organization": 120,
    "location": 120,
    "specialties": 160,
    "experience": 160,
    "bio": 1600,
    "contact_email": 254,
}

CONTACT_EMAIL_PATTERN = re.compile(
    r"[a-z0-9.!#$%&'*+/=?^_`{|}~-]+"
    r"@[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
    r"(?:\.[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)*",
    re.ASCII | re.IGNORECASE,
)


class CoachingError(ValueError):
    pass



def coach_profile(coach_id: str) -> dict | None:
    return firestore.get_store().get(f"coachProfiles/{coach_id}")


def coach_profiles() -> dict[str, dict]:
    return {row["coach_id"]: row for row in firestore.get_store().list("coachProfiles")}


def save_coach_profile(profile: dict) -> None:
    values = {field: profile[field] for field in PROFILE_LIMITS}
    values.update(coach_id=profile["coach_id"], accepting_requests=profile["accepting_requests"])
    firestore.get_store().set(f"coachProfiles/{profile['coach_id']}", values)


def player_request(player_id: str) -> dict | None:
    db = firestore.get_store()
    index = db.get(f"playerRequests/{player_id}")
    return db.get(f"coachRequests/{index['id']}") if index else None


def coach_requests(coach_id: str) -> list[dict]:
    rows = firestore.get_store().list("coachRequests", coach_id=coach_id)
    return sorted(
        (row for row in rows if row["status"] in {"pending", "approved"}),
        key=lambda row: (row.get("created_at") or "", row["id"]), reverse=True,
    )


def send_request(player_id: str, coach_id: str) -> None:
    if player_id == coach_id:
        raise CoachingError("Choose another coach.")

    def apply(tx):
        profile = tx.get(f"coachProfiles/{coach_id}")
        if profile is not None and not profile["accepting_requests"]:
            raise CoachingError("This coach has paused new connection requests.")
        index_path = f"playerRequests/{player_id}"
        index = tx.get(index_path)
        if index:
            request = tx.get(f"coachRequests/{index['id']}")
            if request and request["status"] in {"pending", "approved"}:
                raise CoachingError("You already have a pending request or an approved coach.")
        key = randbits(52)
        tx.set(f"coachRequests/{key}", {
            "id": key, "player_id": player_id, "coach_id": coach_id, "status": "pending",
            "athlete_id": None, "created_at": storage._now_utc().isoformat(),
        })
        tx.set(index_path, {"id": key})

    firestore.get_store().atomic(apply)


def cancel_request(player_id: str, request_id: int) -> None:
    path = f"coachRequests/{request_id}"

    def apply(tx):
        request = tx.get(path)
        if request is None or request["player_id"] != player_id or request["status"] != "pending":
            raise CoachingError("This request is no longer pending.")
        tx.set(path, {**request, "status": "cancelled"})

    firestore.get_store().atomic(apply)


def review_request(
    coach_id: str, request_id: int, decision: str, profile: str, name: str,
) -> None:
    path = f"coachRequests/{request_id}"

    def apply(tx):
        request = tx.get(path)
        if request is None or request["coach_id"] != coach_id or request["status"] != "pending":
            raise CoachingError("This request is no longer pending.")
        if decision == "decline":
            tx.set(path, {**request, "status": "declined"})
            return

        if profile == "new":
            if not name or len(name) > 120:
                raise CoachingError("Enter a roster name of 120 characters or fewer.")
            existing = tx.list(storage.collection("athletes"))
            if any(row["name"].casefold() == name.casefold() for row in existing):
                raise CoachingError("That roster name already exists. Select the correct profile or enter a different name.")
            team = storage.named_record("teams", "Unassigned", transaction=tx)
            athlete_id = storage.named_record("athletes", name, team_id=team, transaction=tx)
        elif profile.isascii() and profile.isdigit() and len(profile) <= 18:
            athlete_id = int(profile)
            if tx.get(f"{storage.collection('athletes')}/{athlete_id}") is None:
                raise CoachingError("Choose an athlete from your roster.")
        else:
            raise CoachingError("Choose a roster profile or create one.")

        link = f"{storage.collection('playerLinks')}/{athlete_id}"
        if tx.get(link) is not None:
            raise CoachingError("This roster profile is already connected to a player account.")
        tx.set(link, {"id": request_id})
        tx.set(path, {**request, "status": "approved", "athlete_id": athlete_id})

    firestore.get_store().atomic(apply)
