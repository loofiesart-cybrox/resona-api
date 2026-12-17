"""RESONA x Renaiss Hybrid Taste Engine API (Stage 2)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pinecone import Pinecone
from pydantic import BaseModel, Field, field_validator

_API_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _API_DIR.parent
if str(_API_DIR) not in sys.path:
    sys.path.insert(0, str(_API_DIR))

import image_cache
import storage

logger = logging.getLogger(__name__)

# Load .env from resona-api/.env first, then workspace root /home/cybrox/Resona/.env
_ROOT_ENV = _ROOT_DIR / ".env"
load_dotenv(_API_DIR / ".env")
if _ROOT_ENV.exists():
    # Override placeholder/empty values so pasting the key in root .env always works
    _cur_key = os.environ.get("PINECONE_API_KEY", "").strip()
    load_dotenv(_ROOT_ENV, override=(not _cur_key or _cur_key == "REPLACE_ME"))

PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY", "").strip()
PINECONE_INDEX = os.environ.get("PINECONE_INDEX", "resona-base-pilot").strip() or "resona-base-pilot"
PINECONE_NAMESPACE = os.environ.get("PINECONE_NAMESPACE", "renaiss-live").strip() or "renaiss-live"

def _build_cors_config(
    raw_origins: str,
    extra_origin_regex: str = "",
) -> tuple[list[str], str]:
    """Normalize CORS_ORIGINS (stripping trailing slashes) and build origin regex."""
    parsed = [
        origin.strip().rstrip("/")
        for origin in raw_origins.split(",")
        if origin.strip()
    ]
    local_regex = r"^http://(localhost|127\.0\.0\.1)(:\d+)?$"
    if "*" in parsed:
        return [o for o in parsed if o != "*"], r"^https?://.*$"

    regex_parts = [local_regex]
    cleaned_extra = extra_origin_regex.strip()
    if cleaned_extra:
        regex_parts.append(cleaned_extra)
    combined_regex = "|".join(f"(?:{part})" for part in regex_parts) if len(regex_parts) > 1 else regex_parts[0]
    return parsed, combined_regex


_CORS_ORIGINS, _CORS_REGEX = _build_cors_config(
    os.environ.get("CORS_ORIGINS", "https://resona-widget.vercel.app"),
    os.environ.get("CORS_ORIGIN_REGEX", ""),
)

MoodType = Literal[
    "hyped",
    "happy",
    "chill",
    "loved",
    "sad",
    "lonely",
    "angry",
    "stressed",
]
GameFilterType = Literal["pokemon", "one_piece", "all"]
PriorityType = Literal["artwork", "collectibility", "value"]

CANONICAL_MOODS: tuple[str, ...] = (
    "hyped",
    "happy",
    "chill",
    "loved",
    "sad",
    "lonely",
    "angry",
    "stressed",
)

MOOD_ALIASES: dict[str, str] = {
    # Canonical keys
    **{m: m for m in CANONICAL_MOODS},
    # Everyday aliases
    "excited": "hyped",
    "fired up": "hyped",
    "fired-up": "hyped",
    "pumped": "hyped",
    "hype": "hyped",
    "bold": "hyped",
    "joyful": "happy",
    "joy": "happy",
    "upbeat": "happy",
    "cheerful": "happy",
    "calm": "chill",
    "tired": "chill",
    "peaceful": "chill",
    "relaxed": "chill",
    "serene": "chill",
    "nostalgic": "loved",
    "warm": "loved",
    "grateful": "loved",
    "affectionate": "loved",
    "love": "loved",
    "down": "sad",
    "blue": "sad",
    "melancholy": "sad",
    "alone": "lonely",
    "moody": "lonely",
    "isolated": "lonely",
    "mysterious": "lonely",
    "mad": "angry",
    "frustrated": "angry",
    "furious": "angry",
    "rage": "angry",
    "anxious": "stressed",
    "overwhelmed": "stressed",
    "tense": "stressed",
    "stress": "stressed",
}

PRIORITY_WEIGHTS: dict[str, dict[str, float]] = {
    "artwork": {"visualAffinity": 0.72, "collectibility": 0.16, "value": 0.12},
    "collectibility": {"visualAffinity": 0.30, "collectibility": 0.55, "value": 0.15},
    "value": {"visualAffinity": 0.30, "collectibility": 0.15, "value": 0.55},
}

STATUS_ACTION_LABELS: dict[str, str] = {
    "LISTED": "Buy now on Renaiss",
    "MAKE_OFFER": "Make an offer on Renaiss",
    "POOL": "In active Renaiss pack",
}

GRADER_PRESTIGE: dict[str, float] = {
    "BGS": 0.23,
    "PSA": 0.20,
    "CGC": 0.17,
    "RAW": 0.05,
}

ROCCHIO_LIKE_ALPHA = 0.25
ROCCHIO_REJECT_BETA = 0.20
LISTED_TIEBREAK_BOOST = 0.03
PINECONE_TOP_K = 40
ONE_PIECE_MIN_POOL = 6
ONE_PIECE_FALLBACK_TOP_K = 20

app = FastAPI(
    title="RESONA x Renaiss Taste Discovery API",
    version="2.1.0-stage2",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS_ORIGINS,
    allow_origin_regex=_CORS_REGEX,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)
storage.init_db()


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Return structured JSON errors inside CORS middleware on unexpected failures."""
    logger.exception("Unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error: {exc.__class__.__name__}: {exc}"},
    )


def _load_mood_anchors() -> dict[str, np.ndarray]:
    """Load precomputed 512-dim CLIP text anchors for 0ms runtime inference."""
    candidates = [
        _API_DIR / "mood_anchors.json",
        _ROOT_DIR / "indexer" / "mood_anchors.json",
    ]
    for path in candidates:
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                payload = json.load(f)
            raw_anchors = payload.get("anchors") or {}
            anchors: dict[str, np.ndarray] = {}
            for mood_key, vec in raw_anchors.items():
                arr = np.asarray(vec, dtype=np.float32)
                norm = float(np.linalg.norm(arr))
                anchors[mood_key] = arr / norm if norm > 0 else arr
            if anchors:
                logger.info("Loaded %d mood anchors from %s", len(anchors), path)
                return anchors
    logger.warning("mood_anchors.json not found; /v1/discover will require generated anchors.")
    return {}


def _load_mood_quotes() -> dict[str, list[str]]:
    """Load curated human-first quote bank from mood_quotes.json."""
    path = _API_DIR / "mood_quotes.json"
    if not path.exists():
        logger.warning("mood_quotes.json not found at %s", path)
        return {}
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    quotes: dict[str, list[str]] = {}
    for mood_key, items in raw.items():
        if isinstance(items, list):
            cleaned = [str(q).strip() for q in items if str(q).strip()]
            if cleaned:
                quotes[str(mood_key)] = cleaned
    logger.info("Loaded quote bank (%d moods)", len(quotes))
    return quotes


MOOD_ANCHORS: dict[str, np.ndarray] = _load_mood_anchors()
MOOD_QUOTES: dict[str, list[str]] = _load_mood_quotes()
_pinecone_index: Any = None
_pinecone_lock = threading.Lock()
_VECTOR_CACHE: OrderedDict[tuple[int, str], np.ndarray] = OrderedDict()
_VECTOR_CACHE_LOCK = threading.Lock()
_VECTOR_CACHE_MAX = 2048
_QUERY_CACHE: OrderedDict[tuple[Any, ...], tuple[float, list[dict[str, Any]], bool]] = OrderedDict()
_QUERY_CACHE_LOCK = threading.Lock()
_QUERY_CACHE_TTL_SECONDS = 60.0
_QUERY_CACHE_MAX = 128


def _is_pinecone_key_configured() -> bool:
    return bool(PINECONE_API_KEY) and PINECONE_API_KEY != "REPLACE_ME"


def get_pinecone_index() -> Any:
    """Thread-safely initialize Pinecone index so app boots cleanly before key is set."""
    global _pinecone_index
    if not _is_pinecone_key_configured():
        raise HTTPException(
            status_code=503,
            detail="PINECONE_API_KEY is not configured. Add your real key to .env and restart.",
        )
    if _pinecone_index is None:
        with _pinecone_lock:
            if _pinecone_index is None:
                pc = Pinecone(
                    api_key=PINECONE_API_KEY,
                    timeout=45.0,
                    connection_pool_maxsize=16,
                )
                _pinecone_index = pc.Index(PINECONE_INDEX)
    return _pinecone_index


def _pinecone_call_with_retry(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Retry transient Pinecone timeouts/network errors before returning 504."""
    last_exc: Optional[Exception] = None
    for attempt in range(3):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            last_exc = exc
            name = exc.__class__.__name__
            is_transient = isinstance(exc, TimeoutError) or "Timeout" in name or "Connection" in name
            if not is_transient or attempt == 2:
                if is_transient:
                    logger.warning("Pinecone request timed out after %d attempts: %s", attempt + 1, exc)
                    raise HTTPException(
                        status_code=504,
                        detail="Pinecone read timed out. Please retry in a moment.",
                    ) from exc
                raise
            logger.warning("Transient Pinecone error (attempt %d/3): %s", attempt + 1, exc)
            time.sleep(0.35 * (attempt + 1))
    raise HTTPException(status_code=504, detail=f"Pinecone request failed: {last_exc}")


class DiscoverRequest(BaseModel):
    mood: str
    game: GameFilterType = "all"
    priority: PriorityType = "artwork"
    budget: Optional[float] = Field(default=None, gt=0)
    listedOnly: bool = False
    likedIds: Optional[list[str]] = None
    rejectedIds: Optional[list[str]] = None
    excludeIds: Optional[list[str]] = None
    usedQuotes: Optional[list[str]] = None
    limit: int = Field(default=12, ge=1, le=40)

    @field_validator("mood", mode="before")
    @classmethod
    def resolve_mood_alias(cls, v: Any) -> str:
        raw = str(v or "").strip().lower()
        resolved = MOOD_ALIASES.get(raw)
        if not resolved:
            valid = ", ".join(CANONICAL_MOODS)
            raise ValueError(f"Unsupported mood '{v}'. Choose one of: {valid}")
        return resolved


def _extract_fetch_vectors(fetch_resp: Any) -> dict[str, np.ndarray]:
    """Extract {id: np.ndarray} from Pinecone fetch response across SDK versions."""
    if isinstance(fetch_resp, dict):
        raw_vectors = fetch_resp.get("vectors") or {}
    else:
        raw_vectors = getattr(fetch_resp, "vectors", None) or {}
    if not raw_vectors:
        return {}

    parsed: dict[str, np.ndarray] = {}
    for vid, record in raw_vectors.items():
        if isinstance(record, dict):
            values = record.get("values")
        else:
            values = getattr(record, "values", None)
        if values:
            parsed[str(vid)] = np.asarray(values, dtype=np.float32)
    return parsed


def _extract_matches(query_resp: Any) -> list[dict[str, Any]]:
    """Normalize Pinecone query matches into plain dicts."""
    if isinstance(query_resp, dict):
        raw_matches = query_resp.get("matches") or []
    else:
        raw_matches = getattr(query_resp, "matches", None) or []
    matches: list[dict[str, Any]] = []
    for m in raw_matches or []:
        if isinstance(m, dict):
            matches.append(
                {
                    "id": str(m.get("id", "")),
                    "score": float(m.get("score", 0.0)),
                    "metadata": m.get("metadata") or {},
                }
            )
        else:
            matches.append(
                {
                    "id": str(getattr(m, "id", "")),
                    "score": float(getattr(m, "score", 0.0)),
                    "metadata": dict(getattr(m, "metadata", {}) or {}),
                }
            )
    return matches


def _build_taste_vector(
    index: Any,
    mood: str,
    liked_ids: list[str],
    rejected_ids: list[str],
) -> tuple[np.ndarray, bool]:
    """Compute normalized 512-dim taste vector with live Rocchio feedback."""
    base = MOOD_ANCHORS.get(mood)
    if base is None:
        raise HTTPException(
            status_code=503,
            detail=f"Mood anchor '{mood}' missing. Run indexer/mood_anchors.py to regenerate mood_anchors.json.",
        )

    feedback_ids = list(dict.fromkeys([*liked_ids, *rejected_ids]))
    if not feedback_ids:
        return base, False

    idx_key = id(index)
    fetched: dict[str, np.ndarray] = {}
    missing_ids: list[str] = []
    with _VECTOR_CACHE_LOCK:
        for tid in feedback_ids:
            cached_vec = _VECTOR_CACHE.get((idx_key, tid))
            if cached_vec is not None:
                _VECTOR_CACHE.move_to_end((idx_key, tid))
                fetched[tid] = cached_vec
            else:
                missing_ids.append(tid)

    if missing_ids:
        remote_vecs = _extract_fetch_vectors(
            _pinecone_call_with_retry(
                index.fetch, ids=missing_ids, namespace=PINECONE_NAMESPACE
            )
        )
        with _VECTOR_CACHE_LOCK:
            for tid, vec in remote_vecs.items():
                fetched[tid] = vec
                _VECTOR_CACHE[(idx_key, tid)] = vec
                _VECTOR_CACHE.move_to_end((idx_key, tid))
                while len(_VECTOR_CACHE) > _VECTOR_CACHE_MAX:
                    _VECTOR_CACHE.popitem(last=False)
    liked_vecs = [fetched[tid] for tid in liked_ids if tid in fetched]
    rejected_vecs = [fetched[tid] for tid in rejected_ids if tid in fetched]

    updated = base.copy()
    applied = False
    if liked_vecs:
        liked_mean = np.mean(np.stack(liked_vecs, axis=0), axis=0)
        updated = updated + ROCCHIO_LIKE_ALPHA * liked_mean
        applied = True
    if rejected_vecs:
        rejected_mean = np.mean(np.stack(rejected_vecs, axis=0), axis=0)
        updated = updated - ROCCHIO_REJECT_BETA * rejected_mean
        applied = True

    norm = float(np.linalg.norm(updated))
    if norm <= 1e-8:
        return base, applied
    return updated / norm, applied


def _build_pinecone_filter(
    game: Optional[str],
    budget: Optional[float],
    listed_only: bool = False,
) -> Optional[dict[str, Any]]:
    conditions: list[dict[str, Any]] = []
    if game and game != "all":
        conditions.append({"game": {"$eq": game}})
    if budget is not None:
        conditions.append({"effectivePriceUsd": {"$lte": float(budget)}})
    if listed_only:
        conditions.append({"status": {"$eq": "LISTED"}})
    if not conditions:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}


def _select_quote(token_id: str, mood: str, used_quotes: set[str]) -> str:
    """Select a deterministic, non-repeating human quote for (tokenId, mood)."""
    bank = MOOD_QUOTES.get(mood) or MOOD_QUOTES.get("chill") or []
    if not bank:
        return "You showed up today—keep trusting what feels unmistakably yours."

    digest = hashlib.sha256(f"{token_id}:{mood}".encode("utf-8")).digest()
    start_idx = int.from_bytes(digest[:8], "big") % len(bank)

    for offset in range(len(bank)):
        candidate = bank[(start_idx + offset) % len(bank)]
        if candidate not in used_quotes:
            used_quotes.add(candidate)
            return candidate

    # If all quotes in this mood were exhausted in one session, cycle cleanly
    chosen = bank[start_idx]
    used_quotes.add(chosen)
    return chosen


def _score_candidate(
    match: dict[str, Any],
    priority: str,
) -> dict[str, Any]:
    """Score a Pinecone match across visualAffinity, collectibility, and value."""
    meta = match["metadata"]
    raw_clip_sim = float(match["score"])

    # Text-to-image CLIP cosine similarity typically falls in [0.14, 0.36]
    visual_norm = float(np.clip((raw_clip_sim - 0.14) / 0.22, 0.0, 1.0))

    grader = str(meta.get("grader") or "RAW").upper()
    grade_numeric = float(meta.get("gradeNumeric") or 0.0)
    prestige = GRADER_PRESTIGE.get(grader, 0.10)
    if grader == "BGS" and grade_numeric >= 9.5:
        prestige = 0.25
    grade_part = min(max(grade_numeric, 0.0) / 10.0, 1.0) * 0.75
    collectibility_norm = float(np.clip(grade_part + prestige, 0.0, 1.0))

    ask_usd_raw = meta.get("askPriceUsd")
    fmv_usd_raw = meta.get("fmvUsd")
    eff_usd_raw = meta.get("effectivePriceUsd")
    ask_usd = float(ask_usd_raw) if ask_usd_raw is not None else None
    fmv_usd = float(fmv_usd_raw) if fmv_usd_raw is not None else None
    effective_price_usd = (
        float(eff_usd_raw)
        if eff_usd_raw is not None
        else (ask_usd if ask_usd is not None else fmv_usd)
    )
    status = str(meta.get("status") or ("LISTED" if ask_usd is not None else "MAKE_OFFER"))
    if status not in STATUS_ACTION_LABELS:
        status = "LISTED" if ask_usd is not None else "MAKE_OFFER"

    discount_pct: Optional[float] = None
    if status == "LISTED" and ask_usd is not None and fmv_usd is not None and fmv_usd > 0:
        discount_pct = (fmv_usd - ask_usd) / fmv_usd
        # 0% discount -> 0.50; +35% below FMV -> 1.0; -35% above FMV -> 0.0
        value_norm = float(np.clip(0.50 + (discount_pct / 0.70), 0.0, 1.0))
    elif status == "LISTED" and ask_usd is not None:
        value_norm = 0.40
    elif status == "MAKE_OFFER" and fmv_usd is not None:
        value_norm = 0.32
    elif status == "MAKE_OFFER":
        value_norm = 0.22
    else:
        value_norm = 0.20

    weights = PRIORITY_WEIGHTS[priority]
    contributions = {
        "visualAffinity": weights["visualAffinity"] * visual_norm,
        "collectibility": weights["collectibility"] * collectibility_norm,
        "value": weights["value"] * value_norm,
    }
    listed_boost = LISTED_TIEBREAK_BOOST if status == "LISTED" else 0.0
    final_score = sum(contributions.values()) + listed_boost

    color_tags = [str(t) for t in (meta.get("colorTags") or [])]
    grade_str = str(meta.get("grade") or "")
    token_id = str(meta.get("tokenId") or match["id"])

    return {
        "tokenId": token_id,
        "name": str(meta.get("name") or ""),
        "game": str(meta.get("game") or "pokemon"),
        "set": str(meta.get("set") or ""),
        "grader": grader,
        "grade": grade_str,
        "gradeNumeric": grade_numeric,
        "askPriceUsd": ask_usd,
        "fmvUsd": fmv_usd,
        "effectivePriceUsd": effective_price_usd,
        "status": status,
        "actionLabel": STATUS_ACTION_LABELS[status],
        "imageUrl": str(meta.get("imageUrl") or ""),
        "renaissUrl": str(meta.get("renaissUrl") or f"https://www.renaiss.xyz/card/{token_id}"),
        "palette": [str(c) for c in (meta.get("palette") or [])],
        "colorTags": color_tags,
        "score": round(final_score, 4),
        "scoreBreakdown": {
            "visualAffinity": round(visual_norm, 4),
            "rawClipSimilarity": round(raw_clip_sim, 4),
            "collectibility": round(collectibility_norm, 4),
            "value": round(value_norm, 4),
            "listedBoost": listed_boost,
            "discountPct": round(discount_pct * 100.0, 2) if discount_pct is not None else None,
            "weights": weights,
        },
        "quote": "",
        "whyThisCard": "",
    }


def _balance_cross_ip(
    scored: list[dict[str, Any]],
    limit: int,
) -> list[dict[str, Any]]:
    """Keep strong One Piece matches visible alongside deeper Pokémon inventory."""
    pokemon_cards = [c for c in scored if c["game"] == "pokemon"]
    one_piece_cards = [c for c in scored if c["game"] == "one_piece"]
    if not pokemon_cards or not one_piece_cards:
        return scored[:limit]

    target_op = min(len(one_piece_cards), max(2, limit // 4))
    best_overall_score = scored[0]["score"]
    competitive_op = [
        c for c in one_piece_cards if c["score"] >= best_overall_score * 0.55
    ][:target_op]

    if not competitive_op:
        return scored[:limit]

    chosen_ids: set[str] = set()
    result: list[dict[str, Any]] = []
    op_iter = iter(competitive_op)
    poke_iter = iter(pokemon_cards)

    for idx in range(limit):
        pick: Optional[dict[str, Any]] = None
        if idx % 3 == 2:
            pick = next(op_iter, None)
        if pick is None:
            pick = next(poke_iter, None)
        if pick is None:
            pick = next(op_iter, None)
        if pick is not None and pick["tokenId"] not in chosen_ids:
            chosen_ids.add(pick["tokenId"])
            result.append(pick)

    if len(result) < limit:
        for c in scored:
            if c["tokenId"] not in chosen_ids:
                chosen_ids.add(c["tokenId"])
                result.append(c)
                if len(result) >= limit:
                    break

    return result


@app.get("/")
@app.get("/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "resona-renaiss-api",
        "pineconeConfigured": _is_pinecone_key_configured(),
        "index": PINECONE_INDEX,
        "namespace": PINECONE_NAMESPACE,
        "moodsLoaded": sorted(MOOD_ANCHORS.keys()),
        "quoteBankMoods": sorted(MOOD_QUOTES.keys()),
    }


class ProfileEventRequest(BaseModel):
    eventType: Literal["pull", "like", "pass", "mood_switch", "renaiss_click"]
    mood: Optional[str] = None
    tokenId: Optional[str] = None
    game: Optional[Literal["pokemon", "one_piece", "all"]] = None
    priceUsd: Optional[float] = None
    gamePref: Optional[GameFilterType] = None
    priorityPref: Optional[PriorityType] = None
    budgetPref: Optional[float] = Field(default=None, gt=0)

    @field_validator("mood", mode="before")
    @classmethod
    def resolve_optional_mood(cls, v: Any) -> Optional[str]:
        if v is None or str(v).strip() == "":
            return None
        raw = str(v).strip().lower()
        return MOOD_ALIASES.get(raw, raw)


def _validate_profile_id(profile_id: str) -> str:
    cleaned = profile_id.strip()
    if not cleaned or len(cleaned) > 128:
        raise HTTPException(status_code=400, detail="Invalid profile_id.")
    return cleaned


@app.get("/v1/profile/{profile_id}")
def read_collector_profile(profile_id: str) -> dict[str, Any]:
    pid = _validate_profile_id(profile_id)
    return storage.get_profile(pid)


@app.post("/v1/profile/{profile_id}/event")
def log_collector_event(profile_id: str, req: ProfileEventRequest) -> dict[str, Any]:
    pid = _validate_profile_id(profile_id)
    budget_arg: Any = (
        req.budgetPref if "budgetPref" in req.model_fields_set else storage._UNSET
    )
    return storage.record_event(
        profile_id=pid,
        event_type=req.eventType,
        mood=req.mood,
        token_id=req.tokenId,
        game=req.game,
        price_usd=req.priceUsd,
        game_pref=req.gamePref,
        priority_pref=req.priorityPref,
        budget_pref=budget_arg,
    )


@app.delete("/v1/profile/{profile_id}")
def reset_collector_profile(profile_id: str) -> dict[str, Any]:
    pid = _validate_profile_id(profile_id)
    return storage.delete_profile(pid)


@app.get("/v1/admin/summary")
def admin_summary(
    x_admin_key: Optional[str] = Header(default=None, alias="X-Admin-Key"),
) -> dict[str, Any]:
    expected = os.environ.get("ADMIN_KEY", "").strip()
    if not expected:
        raise HTTPException(status_code=503, detail="ADMIN_KEY is not configured.")
    if not x_admin_key or x_admin_key.strip() != expected:
        raise HTTPException(status_code=401, detail="Unauthorized: invalid X-Admin-Key.")
    return storage.get_admin_summary()


@app.get("/v1/image")
def proxy_image(
    url: str = Query(..., min_length=8),
    w: int = Query(default=image_cache.DEFAULT_WIDTH, ge=64, le=1200),
) -> Response:
    """Serve resized, cached WebP card images with immutable browser cache headers."""
    try:
        webp_bytes = image_cache.get_optimized_image(url=url, width=w)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.warning("Image proxy failed for %s: %s", url, exc)
        raise HTTPException(status_code=502, detail="Unable to fetch upstream image.") from exc

    return Response(
        content=webp_bytes,
        media_type="image/webp",
        headers={
            "Cache-Control": "public, max-age=604800, immutable",
        },
    )


@app.post("/v1/discover")
def discover_cards(req: DiscoverRequest) -> dict[str, Any]:
    index = get_pinecone_index()

    liked_ids = [str(tid).strip() for tid in (req.likedIds or []) if str(tid).strip()]
    rejected_ids = [str(tid).strip() for tid in (req.rejectedIds or []) if str(tid).strip()]
    exclude_ids = [str(tid).strip() for tid in (req.excludeIds or []) if str(tid).strip()]
    blocked_set = set(rejected_ids) | set(exclude_ids)

    query_cache_key = (
        id(index),
        req.mood,
        req.game,
        req.budget,
        req.listedOnly,
        tuple(liked_ids),
        tuple(rejected_ids),
    )
    now_mono = time.monotonic()
    cached_entry: Optional[tuple[float, list[dict[str, Any]], bool]] = None
    with _QUERY_CACHE_LOCK:
        entry = _QUERY_CACHE.get(query_cache_key)
        if entry is not None and (now_mono - entry[0]) <= _QUERY_CACHE_TTL_SECONDS:
            _QUERY_CACHE.move_to_end(query_cache_key)
            cached_entry = entry

    if cached_entry is not None:
        _, cached_matches, cross_ip_fallback_used = cached_entry
        rocchio_applied = bool(liked_ids or rejected_ids)
    else:
        taste_vector, rocchio_applied = _build_taste_vector(
            index=index,
            mood=req.mood,
            liked_ids=liked_ids,
            rejected_ids=rejected_ids,
        )
        query_vec = taste_vector.tolist()

        primary_filter = _build_pinecone_filter(
            game=None if req.game == "all" else req.game,
            budget=req.budget,
            listed_only=req.listedOnly,
        )
        primary_resp = _pinecone_call_with_retry(
            index.query,
            namespace=PINECONE_NAMESPACE,
            vector=query_vec,
            top_k=PINECONE_TOP_K,
            filter=primary_filter,
            include_metadata=True,
        )
        raw_by_id: dict[str, dict[str, Any]] = {}
        for match in _extract_matches(primary_resp):
            tid = str(match["metadata"].get("tokenId") or match["id"])
            if tid:
                raw_by_id[tid] = match

        cross_ip_fallback_used = False
        if req.game == "all":
            op_count = sum(
                1 for m in raw_by_id.values() if m["metadata"].get("game") == "one_piece"
            )
            if op_count < ONE_PIECE_MIN_POOL:
                op_filter = _build_pinecone_filter(
                    game="one_piece",
                    budget=req.budget,
                    listed_only=req.listedOnly,
                )
                op_resp = _pinecone_call_with_retry(
                    index.query,
                    namespace=PINECONE_NAMESPACE,
                    vector=query_vec,
                    top_k=ONE_PIECE_FALLBACK_TOP_K,
                    filter=op_filter,
                    include_metadata=True,
                )
                cross_ip_fallback_used = True
                for match in _extract_matches(op_resp):
                    tid = str(match["metadata"].get("tokenId") or match["id"])
                    if tid and tid not in raw_by_id:
                        raw_by_id[tid] = match

        cached_matches = list(raw_by_id.values())
        with _QUERY_CACHE_LOCK:
            _QUERY_CACHE[query_cache_key] = (
                time.monotonic(),
                cached_matches,
                cross_ip_fallback_used,
            )
            _QUERY_CACHE.move_to_end(query_cache_key)
            while len(_QUERY_CACHE) > _QUERY_CACHE_MAX:
                _QUERY_CACHE.popitem(last=False)

    merged_by_id: dict[str, dict[str, Any]] = {}
    for match in cached_matches:
        tid = str(match["metadata"].get("tokenId") or match["id"])
        if tid and tid not in blocked_set:
            merged_by_id[tid] = match

    scored = [
        _score_candidate(match=m, priority=req.priority)
        for m in merged_by_id.values()
    ]
    scored.sort(key=lambda c: c["score"], reverse=True)

    if req.game == "all":
        recommendations = _balance_cross_ip(scored, req.limit)
    else:
        recommendations = scored[: req.limit]

    used_quotes_set: set[str] = {
        str(q).strip() for q in (req.usedQuotes or []) if str(q).strip()
    }
    for card in recommendations:
        quote = _select_quote(card["tokenId"], req.mood, used_quotes_set)
        card["quote"] = quote
        card["whyThisCard"] = quote

    image_cache.prefetch_images(
        (card["imageUrl"] for card in recommendations),
        width=image_cache.DEFAULT_WIDTH,
    )

    return {
        "mood": req.mood,
        "resolvedMood": req.mood,
        "game": req.game,
        "priority": req.priority,
        "budget": req.budget,
        "listedOnly": req.listedOnly,
        "rocchioApplied": rocchio_applied,
        "crossIpBalanced": req.game == "all",
        "crossIpFallbackQueried": cross_ip_fallback_used,
        "candidateCount": len(scored),
        "recommendations": recommendations,
    }
