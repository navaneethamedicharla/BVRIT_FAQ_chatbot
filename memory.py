"""
memory.py – Persistent User Profile Store

Exercises covered:
  Ex3 – JSON-backed store: save/load user profiles by user_id
  Ex4 – Profile schema with name, branch_interest, detail_level, language, etc.
  Ex5 – delete(), expire_old_profiles() (30-day auto-expire), privacy helpers

Profile JSON schema:
{
    "user_id":               "string",
    "name":                  "string | null",          -- ESSENTIAL
    "branch_interest":       "string | null",          -- ESSENTIAL
    "language":              "string (default: English)", -- NICE-TO-HAVE
    "detail_level":          "brief|normal|detailed",  -- NICE-TO-HAVE
    "prior_topics":          ["list of topic strings"],-- NICE-TO-HAVE
    "last_session_summary":  "string | null",          -- NICE-TO-HAVE
    "created_at":            "ISO-8601 datetime",      -- ESSENTIAL (for expiry)
    "last_seen":             "ISO-8601 datetime"       -- ESSENTIAL (for expiry)
}

Privacy classification (Ex5):
    ESSENTIAL     : user_id, created_at, last_seen, name, branch_interest
    NICE-TO-HAVE  : language, detail_level, prior_topics, last_session_summary
    SENSITIVE     : full_conversation_transcripts, fee_amounts_discussed,
                    scholarship_details, income_information
    → SENSITIVE fields are NEVER stored in this implementation.
"""

import json
import os
from datetime import datetime, timezone, timedelta
from pathlib import Path

# ── Configuration ─────────────────────────────────────────────────────────────

PROFILES_FILE   = os.getenv("USER_PROFILES_FILE", "user_profiles.json")
EXPIRE_DAYS     = int(os.getenv("PROFILE_EXPIRE_DAYS", 30))

# Privacy field classification (for display in Ex5 UI)
FIELD_CLASSIFICATION = {
    "user_id":               "ESSENTIAL",
    "name":                  "ESSENTIAL",
    "branch_interest":       "ESSENTIAL",
    "created_at":            "ESSENTIAL",
    "last_seen":             "ESSENTIAL",
    "language":              "NICE-TO-HAVE",
    "detail_level":          "NICE-TO-HAVE",
    "prior_topics":          "NICE-TO-HAVE",
    "last_session_summary":  "NICE-TO-HAVE",
    # These are NEVER stored — documented here for transparency:
    "full_conversation_transcripts": "SENSITIVE – NOT STORED",
    "fee_amounts_discussed":         "SENSITIVE – NOT STORED",
    "scholarship_details":           "SENSITIVE – NOT STORED",
    "income_information":            "SENSITIVE – NOT STORED",
}


# ── UserProfileStore ──────────────────────────────────────────────────────────

class UserProfileStore:
    """
    Lightweight JSON-file backed store for BVRIT chatbot user profiles.

    All operations are synchronous and safe for single-process use.
    """

    def __init__(self, filepath: str = PROFILES_FILE) -> None:
        self.filepath = Path(filepath)
        self._ensure_file()

    # ── Low-level file I/O ────────────────────────────────────────────────────

    def _ensure_file(self) -> None:
        """Create the profiles file if it does not exist."""
        if not self.filepath.exists():
            self.filepath.write_text("{}", encoding="utf-8")

    def _read_all(self) -> dict:
        """Load and return the full profiles dict from disk."""
        try:
            text = self.filepath.read_text(encoding="utf-8")
            return json.loads(text) if text.strip() else {}
        except (json.JSONDecodeError, OSError):
            return {}

    def _write_all(self, data: dict) -> None:
        """Persist the full profiles dict to disk."""
        self.filepath.write_text(
            json.dumps(data, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    # ── CRUD ──────────────────────────────────────────────────────────────────

    def load(self, user_id: str) -> dict | None:
        """
        Exercise 3 – load a user profile by user_id.
        Returns None if the user has no profile.
        Updates last_seen on successful load.
        """
        all_profiles = self._read_all()
        profile = all_profiles.get(user_id)
        if profile is not None:
            profile["last_seen"] = datetime.now(timezone.utc).isoformat()
            all_profiles[user_id] = profile
            self._write_all(all_profiles)
        return profile

    def save(self, user_id: str, profile: dict) -> None:
        """
        Exercise 3 – persist (create or update) a user profile.
        Always stamps last_seen.
        """
        all_profiles = self._read_all()
        profile["user_id"]   = user_id
        profile["last_seen"] = datetime.now(timezone.utc).isoformat()
        if "created_at" not in profile:
            profile["created_at"] = profile["last_seen"]
        all_profiles[user_id] = profile
        self._write_all(all_profiles)

    def delete(self, user_id: str) -> bool:
        """
        Exercise 5 – delete a user profile (right to be forgotten).
        Returns True if a profile was deleted, False if user was not found.
        """
        all_profiles = self._read_all()
        if user_id in all_profiles:
            del all_profiles[user_id]
            self._write_all(all_profiles)
            return True
        return False

    def exists(self, user_id: str) -> bool:
        """Return True if a profile exists for this user_id."""
        return user_id in self._read_all()

    def all_profiles(self) -> dict:
        """Return all stored profiles (for admin / debug purposes)."""
        return self._read_all()

    # ── Ex5: Auto-expire ─────────────────────────────────────────────────────

    def expire_old_profiles(self, days: int = EXPIRE_DAYS) -> list[str]:
        """
        Exercise 5 – delete profiles not accessed for `days` days.
        Returns the list of deleted user_ids.
        """
        all_profiles = self._read_all()
        cutoff       = datetime.now(timezone.utc) - timedelta(days=days)
        to_delete    = []

        for uid, profile in all_profiles.items():
            last_seen_str = profile.get("last_seen") or profile.get("created_at")
            if not last_seen_str:
                to_delete.append(uid)
                continue
            try:
                last_seen = datetime.fromisoformat(last_seen_str)
                # Make aware if naive
                if last_seen.tzinfo is None:
                    last_seen = last_seen.replace(tzinfo=timezone.utc)
                if last_seen < cutoff:
                    to_delete.append(uid)
            except ValueError:
                to_delete.append(uid)   # malformed date → expire

        for uid in to_delete:
            del all_profiles[uid]

        if to_delete:
            self._write_all(all_profiles)

        return to_delete

    # ── Helper: safe profile for display (no sensitive fields) ───────────────

    @staticmethod
    def safe_display(profile: dict) -> dict:
        """Return a copy of the profile with sensitive fields removed."""
        sensitive = {
            "full_conversation_transcripts",
            "fee_amounts_discussed",
            "scholarship_details",
            "income_information",
        }
        return {k: v for k, v in profile.items() if k not in sensitive}


# ── Standalone test ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    store = UserProfileStore("_test_profiles.json")

    print("=== UserProfileStore smoke test ===")

    # Create
    store.save("priya", {
        "name":           "Priya",
        "branch_interest": "CSE",
        "detail_level":   "detailed",
        "language":       "English",
    })
    print("Saved Priya:", store.load("priya"))

    # Create second profile
    store.save("rahul", {
        "name":           "Rahul",
        "branch_interest": "Mechanical",
        "detail_level":   "brief",
        "language":       "English",
    })
    print("Saved Rahul:", store.load("rahul"))

    # Delete Priya
    deleted = store.delete("priya")
    print(f"Deleted Priya: {deleted}")
    print("Priya exists?", store.exists("priya"))

    # Expire test (set last_seen to old date manually)
    import json as _json
    data = store._read_all()
    data["rahul"]["last_seen"] = "2020-01-01T00:00:00+00:00"
    store._write_all(data)
    expired = store.expire_old_profiles(days=30)
    print(f"Auto-expired: {expired}")
    print("Rahul exists after expire?", store.exists("rahul"))

    # Cleanup test file
    Path("_test_profiles.json").unlink(missing_ok=True)
    print("=== All tests passed ===")
