"""Lightweight SQLite persistence for collector profiles and taste graph events."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal, Optional

logger = logging.getLogger(__name__)
_FALLBACK_DB_PATH = Path(__file__).resolve().with_name("resona_taste.db")
DEFAULT_DB_PATH = Path(
    os.environ.get("RESONA_DB_PATH", "").strip()
    or str(_FALLBACK_DB_PATH)
)
_DB_LOCK = threading.Lock()

EventType = Literal["pull", "like", "pass", "mood_switch", "renaiss_click"]

_MOOD_ARCHETYPES: dict[str, tuple[str, str]] = {
    "lonely": ("Midnight Purist", "late-night indigo shadows and solitary frames"),
    "sad": ("Twilight Archivist", "rain-washed blues and quiet reflective art"),
    "hyped": ("High-Voltage Chaser", "explosive flames, lightning, and bold focal energy"),
    "angry": ("Stormfront Collector", "high-contrast crimson tension and fierce silhouettes"),
    "happy": ("Sunlit Storyteller", "bright daylight scenes and buoyant color palettes"),
    "loved": ("Golden-Hour Curator", "warm amber glow and heartfelt vintage character"),
    "chill": ("Quiet Horizon Hunter", "calm oceanic blues, mint skies, and unbothered poise"),
    "stressed": ("Neon Contrarian", "electric psychic motion and razor-sharp contrast"),
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def _connect(db_path: Path) -> Iterator[sqlite3.Connection]:
    with _DB_LOCK:
        conn = sqlite3.connect(str(db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()


def init_db(db_path: Optional[Path] = None) -> None:
    """Create collector_profiles and taste_events tables if missing."""
    global DEFAULT_DB_PATH
    target = db_path or DEFAULT_DB_PATH
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        if db_path is not None or target == _FALLBACK_DB_PATH:
            raise
        logger.warning(
            "RESONA_DB_PATH parent %s is not writable (%s); falling back to %s",
            target.parent,
            exc,
            _FALLBACK_DB_PATH,
        )
        DEFAULT_DB_PATH = _FALLBACK_DB_PATH
        target = _FALLBACK_DB_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
    with _connect(target) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS collector_profiles (
                profile_id TEXT PRIMARY KEY,
                liked_ids_json TEXT NOT NULL DEFAULT '[]',
                rejected_ids_json TEXT NOT NULL DEFAULT '[]',
                mood_counts_json TEXT NOT NULL DEFAULT '{}',
                game_pref TEXT NOT NULL DEFAULT 'all',
                priority_pref TEXT NOT NULL DEFAULT 'artwork',
                budget_pref REAL,
                archetype TEXT NOT NULL DEFAULT '',
                grade TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS taste_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                profile_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                mood TEXT,
                token_id TEXT,
                game TEXT,
                price_usd REAL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_taste_events_profile ON taste_events(profile_id)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_taste_events_type ON taste_events(event_type)"
        )


def compute_collector_read(
    liked_ids: list[str],
    rejected_ids: list[str],
    mood_counts: dict[str, int],
    events: list[sqlite3.Row],
) -> Optional[dict[str, str]]:
    """Compute Lulu v0 collector archetype, grade, and 1-liner after 3+ taste actions."""
    total_actions = len(events)
    if total_actions < 3:
        return None

    # Dominant mood from mood_counts (fallback to event moods)
    counts = {k: int(v) for k, v in mood_counts.items() if int(v) > 0}
    if not counts:
        for ev in events:
            m = ev["mood"]
            if m:
                counts[m] = counts.get(m, 0) + 1

    dominant_mood = max(counts.items(), key=lambda kv: kv[1])[0] if counts else "chill"
    archetype, visual_note = _MOOD_ARCHETYPES.get(
        dominant_mood,
        ("Tactile Curator", "deliberate visual balance across vaulted slabs"),
    )

    # IP mix across liked / interacted cards
    games = [str(ev["game"]) for ev in events if ev["game"] in ("pokemon", "one_piece")]
    has_pk = "pokemon" in games
    has_op = "one_piece" in games
    if has_pk and has_op:
        ip_phrase = "both Pokémon and One Piece"
    elif has_op:
        ip_phrase = "One Piece slabs"
    elif has_pk:
        ip_phrase = "Pokémon slabs"
    else:
        ip_phrase = "vaulted slabs"

    likes = len(liked_ids)
    passes = len(rejected_ids)
    decisions = likes + passes
    clicks = sum(1 for ev in events if ev["event_type"] == "renaiss_click")

    if total_actions >= 12 and likes >= 3 and clicks >= 1:
        grade = "A+"
    elif total_actions >= 8 and likes >= 2:
        grade = "A"
    elif likes >= 2 or (decisions >= 3 and likes >= 1):
        grade = "A-"
    elif total_actions >= 5:
        grade = "B+"
    else:
        grade = "B"

    if decisions > 0:
        save_pct = round((likes / decisions) * 100)
        one_liner = (
            f"Drawn to {visual_note}—saving {save_pct}% of cards across {ip_phrase}."
        )
    else:
        one_liner = f"Gravitating toward {visual_note} across {ip_phrase}."

    return {
        "archetype": archetype,
        "grade": grade,
        "dominantMood": dominant_mood,
        "oneLiner": one_liner,
    }


def _row_to_profile_dict(
    row: sqlite3.Row,
    events: list[sqlite3.Row],
) -> dict[str, Any]:
    liked_ids = [str(x) for x in json.loads(row["liked_ids_json"] or "[]")]
    rejected_ids = [str(x) for x in json.loads(row["rejected_ids_json"] or "[]")]
    mood_counts = {str(k): int(v) for k, v in json.loads(row["mood_counts_json"] or "{}").items()}
    collector_read = compute_collector_read(liked_ids, rejected_ids, mood_counts, events)

    return {
        "profileId": row["profile_id"],
        "likedIds": liked_ids,
        "rejectedIds": rejected_ids,
        "moodCounts": mood_counts,
        "gamePref": row["game_pref"],
        "priorityPref": row["priority_pref"],
        "budgetPref": row["budget_pref"],
        "totalActions": len(events),
        "collectorRead": collector_read,
        "createdAt": row["created_at"],
        "updatedAt": row["updated_at"],
    }


def get_profile(profile_id: str, db_path: Optional[Path] = None) -> dict[str, Any]:
    """Return existing collector profile or an initialized empty state."""
    target = db_path or DEFAULT_DB_PATH
    init_db(target)
    with _connect(target) as conn:
        row = conn.execute(
            "SELECT * FROM collector_profiles WHERE profile_id = ?",
            (profile_id,),
        ).fetchone()
        if row is None:
            now = _utc_now_iso()
            return {
                "profileId": profile_id,
                "likedIds": [],
                "rejectedIds": [],
                "moodCounts": {},
                "gamePref": "all",
                "priorityPref": "artwork",
                "budgetPref": None,
                "totalActions": 0,
                "collectorRead": None,
                "createdAt": now,
                "updatedAt": now,
            }
        events = conn.execute(
            "SELECT * FROM taste_events WHERE profile_id = ? ORDER BY id ASC",
            (profile_id,),
        ).fetchall()
        return _row_to_profile_dict(row, events)


_UNSET = object()


def record_event(
    profile_id: str,
    event_type: EventType,
    mood: Optional[str] = None,
    token_id: Optional[str] = None,
    game: Optional[str] = None,
    price_usd: Optional[float] = None,
    game_pref: Optional[str] = None,
    priority_pref: Optional[str] = None,
    budget_pref: Any = _UNSET,
    db_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Append a taste event, update collector_profiles, and return updated profile + collectorRead."""
    target = db_path or DEFAULT_DB_PATH
    init_db(target)
    now = _utc_now_iso()

    with _connect(target) as conn:
        row = conn.execute(
            "SELECT * FROM collector_profiles WHERE profile_id = ?",
            (profile_id,),
        ).fetchone()

        if row is None:
            liked_ids: list[str] = []
            rejected_ids: list[str] = []
            mood_counts: dict[str, int] = {}
            cur_game_pref = game_pref or "all"
            cur_priority_pref = priority_pref or "artwork"
            cur_budget_pref = None if budget_pref is _UNSET else budget_pref
            created_at = now
            conn.execute(
                """
                INSERT INTO collector_profiles (
                    profile_id, liked_ids_json, rejected_ids_json, mood_counts_json,
                    game_pref, priority_pref, budget_pref, archetype, grade,
                    created_at, updated_at
                ) VALUES (?, '[]', '[]', '{}', ?, ?, ?, '', '', ?, ?)
                """,
                (profile_id, cur_game_pref, cur_priority_pref, cur_budget_pref, created_at, now),
            )
        else:
            liked_ids = [str(x) for x in json.loads(row["liked_ids_json"] or "[]")]
            rejected_ids = [str(x) for x in json.loads(row["rejected_ids_json"] or "[]")]
            mood_counts = {str(k): int(v) for k, v in json.loads(row["mood_counts_json"] or "{}").items()}
            cur_game_pref = game_pref or row["game_pref"]
            cur_priority_pref = priority_pref or row["priority_pref"]
            cur_budget_pref = row["budget_pref"] if budget_pref is _UNSET else budget_pref

        tid = str(token_id).strip() if token_id else None
        if event_type == "like" and tid:
            if tid not in liked_ids:
                liked_ids.append(tid)
            if tid in rejected_ids:
                rejected_ids = [x for x in rejected_ids if x != tid]
        elif event_type == "pass" and tid:
            if tid not in rejected_ids:
                rejected_ids.append(tid)
            if tid in liked_ids:
                liked_ids = [x for x in liked_ids if x != tid]

        if mood:
            mood_key = mood.strip().lower()
            if event_type in ("like", "pull", "mood_switch", "renaiss_click"):
                mood_counts[mood_key] = mood_counts.get(mood_key, 0) + 1

        conn.execute(
            """
            INSERT INTO taste_events (
                profile_id, event_type, mood, token_id, game, price_usd, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (profile_id, event_type, mood, tid, game, price_usd, now),
        )

        events = conn.execute(
            "SELECT * FROM taste_events WHERE profile_id = ? ORDER BY id ASC",
            (profile_id,),
        ).fetchall()

        collector_read = compute_collector_read(liked_ids, rejected_ids, mood_counts, events)
        archetype = collector_read["archetype"] if collector_read else ""
        grade = collector_read["grade"] if collector_read else ""

        conn.execute(
            """
            UPDATE collector_profiles
            SET liked_ids_json = ?,
                rejected_ids_json = ?,
                mood_counts_json = ?,
                game_pref = ?,
                priority_pref = ?,
                budget_pref = ?,
                archetype = ?,
                grade = ?,
                updated_at = ?
            WHERE profile_id = ?
            """,
            (
                json.dumps(liked_ids),
                json.dumps(rejected_ids),
                json.dumps(mood_counts),
                cur_game_pref,
                cur_priority_pref,
                cur_budget_pref,
                archetype,
                grade,
                now,
                profile_id,
            ),
        )

        updated_row = conn.execute(
            "SELECT * FROM collector_profiles WHERE profile_id = ?",
            (profile_id,),
        ).fetchone()
        assert updated_row is not None
        profile_dict = _row_to_profile_dict(updated_row, events)

    return {
        "ok": True,
        "profileId": profile_id,
        "totalActions": profile_dict["totalActions"],
        "collectorRead": profile_dict["collectorRead"],
        "profile": profile_dict,
    }


def delete_profile(profile_id: str, db_path: Optional[Path] = None) -> dict[str, Any]:
    """Clear a collector's profile and taste events on explicit Reset Taste."""
    target = db_path or DEFAULT_DB_PATH
    init_db(target)
    with _connect(target) as conn:
        conn.execute("DELETE FROM taste_events WHERE profile_id = ?", (profile_id,))
        conn.execute("DELETE FROM collector_profiles WHERE profile_id = ?", (profile_id,))
    return {"ok": True, "profileId": profile_id, "reset": True}


def get_admin_summary(db_path: Optional[Path] = None) -> dict[str, Any]:
    """Aggregate live collector metrics for /v1/admin/summary and digest reporting."""
    target = db_path or DEFAULT_DB_PATH
    init_db(target)
    with _connect(target) as conn:
        total_collectors = conn.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT profile_id FROM collector_profiles
                UNION
                SELECT DISTINCT profile_id FROM taste_events
            )
            """
        ).fetchone()[0]

        counts_by_type = {
            row["event_type"]: int(row["cnt"])
            for row in conn.execute(
                "SELECT event_type, COUNT(*) AS cnt FROM taste_events GROUP BY event_type"
            ).fetchall()
        }

        top_moods = [
            {"mood": row["mood"], "count": int(row["cnt"])}
            for row in conn.execute(
                """
                SELECT mood, COUNT(*) AS cnt
                FROM taste_events
                WHERE mood IS NOT NULL AND mood != ''
                GROUP BY mood
                ORDER BY cnt DESC
                LIMIT 8
                """
            ).fetchall()
        ]

        top_saved_cards = [
            {
                "tokenId": row["token_id"],
                "saves": int(row["saves"]),
                "game": row["game"],
                "avgPriceUsd": round(float(row["avg_price"]), 2)
                if row["avg_price"] is not None
                else None,
            }
            for row in conn.execute(
                """
                SELECT token_id,
                       COUNT(*) AS saves,
                       MAX(game) AS game,
                       AVG(price_usd) AS avg_price
                FROM taste_events
                WHERE event_type = 'like' AND token_id IS NOT NULL AND token_id != ''
                GROUP BY token_id
                ORDER BY saves DESC, MAX(id) DESC
                LIMIT 5
                """
            ).fetchall()
        ]

    likes = counts_by_type.get("like", 0)
    passes = counts_by_type.get("pass", 0)
    decisions = likes + passes
    save_ratio = round(likes / passes, 3) if passes > 0 else (float(likes) if likes > 0 else 0.0)
    save_rate_pct = round((likes / decisions) * 100.0, 1) if decisions > 0 else 0.0

    return {
        "totalCollectors": int(total_collectors),
        "totalPulls": counts_by_type.get("pull", 0),
        "totalEvents": sum(counts_by_type.values()),
        "topMoods": top_moods,
        "saveVsPass": {
            "likes": likes,
            "passes": passes,
            "ratio": save_ratio,
            "saveRatePct": save_rate_pct,
        },
        "topSavedCards": top_saved_cards,
        "totalRenaissClicks": counts_by_type.get("renaiss_click", 0),
    }
