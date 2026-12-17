"""Unit tests for RESONA x Renaiss Hybrid Taste Engine API (Stage 2)."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

_API_DIR = Path(__file__).resolve().parent
_INDEXER_DIR = _API_DIR.parent / "indexer"
for p in (_API_DIR, _INDEXER_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import main as api_main
import send_digest
import storage
from cropper import SLAB_CROP_RATIOS
from renaiss_client import RenaissClient


class _FakeIndex:
    def __init__(self) -> None:
        self.queries: list[dict] = []

    def fetch(self, ids, namespace=None):
        v_like = np.zeros(512, dtype=np.float32)
        v_like[0] = 1.0
        v_rej = np.zeros(512, dtype=np.float32)
        v_rej[1] = 1.0
        return {
            "vectors": {
                "like1": {"values": v_like.tolist()},
                "rej1": {"values": v_rej.tolist()},
            }
        }

    def query(self, namespace, vector, top_k, filter=None, include_metadata=True):
        self.queries.append({"namespace": namespace, "top_k": top_k, "filter": filter})
        is_op_only = False
        if filter:
            if filter.get("game", {}).get("$eq") == "one_piece":
                is_op_only = True
            elif "$and" in filter:
                is_op_only = any(c.get("game", {}).get("$eq") == "one_piece" for c in filter["$and"])

        if is_op_only:
            return {
                "matches": [
                    {
                        "id": "908334509",
                        "score": 0.28,
                        "metadata": {
                            "tokenId": "908334509",
                            "name": "BGS 9.5 Queen",
                            "game": "one_piece",
                            "set": "ST04",
                            "grader": "BGS",
                            "grade": "9.5 Gem Mint",
                            "gradeNumeric": 9.5,
                            "askPriceUsd": 112.2,
                            "fmvUsd": 134.8,
                            "effectivePriceUsd": 112.2,
                            "status": "LISTED",
                            "imageUrl": "https://example.com/op1.jpg",
                            "renaissUrl": "https://www.renaiss.xyz/card/908334509",
                            "palette": ["#565771"],
                            "colorTags": ["oceanic"],
                        },
                    },
                    {
                        "id": "908334510",
                        "score": 0.29,
                        "metadata": {
                            "tokenId": "908334510",
                            "name": "BGS 10 Shanks",
                            "game": "one_piece",
                            "set": "OP01",
                            "grader": "BGS",
                            "grade": "10 Pristine",
                            "gradeNumeric": 10.0,
                            "fmvUsd": 95.0,
                            "effectivePriceUsd": 95.0,
                            "status": "MAKE_OFFER",
                            "imageUrl": "https://example.com/op_offer.jpg",
                            "renaissUrl": "https://www.renaiss.xyz/card/908334510",
                            "palette": ["#A02020"],
                            "colorTags": ["fiery"],
                        },
                    },
                ]
            }

        return {
            "matches": [
                {
                    "id": "pk_listed",
                    "score": 0.28,
                    "metadata": {
                        "tokenId": "pk_listed",
                        "name": "PSA 10 Charizard (Listed)",
                        "game": "pokemon",
                        "set": "SV3",
                        "grader": "PSA",
                        "grade": "10 Gem Mint",
                        "gradeNumeric": 10.0,
                        "askPriceUsd": 80.0,
                        "fmvUsd": 100.0,
                        "effectivePriceUsd": 80.0,
                        "status": "LISTED",
                        "imageUrl": "https://example.com/pk1.jpg",
                        "renaissUrl": "https://www.renaiss.xyz/card/pk_listed",
                        "palette": ["#C84220"],
                        "colorTags": ["fiery"],
                    },
                },
                {
                    "id": "pk_offer",
                    "score": 0.28,
                    "metadata": {
                        "tokenId": "pk_offer",
                        "name": "PSA 10 Pikachu (Make Offer)",
                        "game": "pokemon",
                        "set": "SV2",
                        "grader": "PSA",
                        "grade": "10 Gem Mint",
                        "gradeNumeric": 10.0,
                        "fmvUsd": 100.0,
                        "effectivePriceUsd": 100.0,
                        "status": "MAKE_OFFER",
                        "imageUrl": "https://example.com/pk2.jpg",
                        "renaissUrl": "https://www.renaiss.xyz/card/pk_offer",
                        "palette": ["#E6C85D"],
                        "colorTags": ["golden"],
                    },
                },
                {
                    "id": "pk_pool",
                    "score": 0.27,
                    "metadata": {
                        "tokenId": "pk_pool",
                        "name": "PSA 9 Gengar (Pack Pool)",
                        "game": "pokemon",
                        "set": "XY",
                        "grader": "PSA",
                        "grade": "9 Mint",
                        "gradeNumeric": 9.0,
                        "fmvUsd": 65.0,
                        "effectivePriceUsd": 65.0,
                        "status": "POOL",
                        "imageUrl": "https://example.com/pk3.jpg",
                        "renaissUrl": "https://www.renaiss.xyz/card/pk_pool",
                        "palette": ["#4A2E70"],
                        "colorTags": ["violet"],
                    },
                },
            ]
        }


class TestStage2Api(unittest.TestCase):
    def test_bgs_crop_ratios_updated(self) -> None:
        self.assertEqual(
            SLAB_CROP_RATIOS["BGS"],
            {"top": 0.255, "bottom": 0.105, "left": 0.12, "right": 0.12},
        )

    def test_quote_bank_has_20_plus_per_mood(self) -> None:
        quotes_path = _API_DIR / "mood_quotes.json"
        data = json.loads(quotes_path.read_text(encoding="utf-8"))
        for mood in api_main.CANONICAL_MOODS:
            self.assertIn(mood, data)
            self.assertGreaterEqual(len(data[mood]), 20)
            self.assertEqual(len(set(data[mood])), len(data[mood]))

    def test_all_eight_moods_and_aliases(self) -> None:
        fake = _FakeIndex()
        client = TestClient(api_main.app)
        with patch.object(api_main, "get_pinecone_index", return_value=fake):
            for mood in api_main.CANONICAL_MOODS:
                res = client.post("/v1/discover", json={"mood": mood, "limit": 5})
                self.assertEqual(res.status_code, 200, msg=f"Failed mood={mood}: {res.text}")
                self.assertEqual(res.json()["mood"], mood)

            alias_cases = [
                ("excited", "hyped"),
                ("fired up", "hyped"),
                ("calm", "chill"),
                ("tired", "chill"),
                ("nostalgic", "loved"),
                ("mad", "angry"),
                ("anxious", "stressed"),
                ("down", "sad"),
                ("alone", "lonely"),
            ]
            for alias, canonical in alias_cases:
                res = client.post("/v1/discover", json={"mood": alias, "limit": 5})
                self.assertEqual(res.status_code, 200, msg=f"Failed alias={alias}: {res.text}")
                self.assertEqual(res.json()["mood"], canonical)

    def test_exclude_ids_and_non_repeating_deterministic_quotes(self) -> None:
        fake = _FakeIndex()
        client = TestClient(api_main.app)
        with patch.object(api_main, "get_pinecone_index", return_value=fake):
            res1 = client.post(
                "/v1/discover",
                json={"mood": "lonely", "game": "all", "excludeIds": ["pk_pool"], "limit": 8},
            )
            self.assertEqual(res1.status_code, 200)
            cards1 = res1.json()["recommendations"]
            ids1 = [c["tokenId"] for c in cards1]
            self.assertNotIn("pk_pool", ids1)

            quotes1 = [c["quote"] for c in cards1]
            self.assertEqual(len(quotes1), len(set(quotes1)))
            for c in cards1:
                self.assertTrue(c["quote"])
                self.assertEqual(c["whyThisCard"], c["quote"])

            # Deterministic across re-renders
            res2 = client.post(
                "/v1/discover",
                json={"mood": "lonely", "game": "all", "excludeIds": ["pk_pool"], "limit": 8},
            )
            cards2 = res2.json()["recommendations"]
            self.assertEqual(
                [(c["tokenId"], c["quote"]) for c in cards1],
                [(c["tokenId"], c["quote"]) for c in cards2],
            )

    def test_cors_allows_vite_localhost_5173(self) -> None:
        client = TestClient(api_main.app)
        for origin in ("http://localhost:5173", "http://127.0.0.1:5173"):
            res = client.options(
                "/v1/discover",
                headers={
                    "Origin": origin,
                    "Access-Control-Request-Method": "POST",
                },
            )
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.headers.get("access-control-allow-origin"), origin)

    def test_normalized_card_statuses_and_effective_price(self) -> None:
        client = RenaissClient()
        listed = client.normalize_card(
            {
                "tokenId": "111",
                "name": "PSA 10 Gem Mint 2024 Pokémon Test #1 Pikachu",
                "askPriceInUSDT": "50000000000000000000",
                "rixPriceInUsd": "6000",
                "frontImageUrl": "https://example.com/1.jpg",
            },
            game_api="POKEMON",
        )
        self.assertEqual(listed.status, "LISTED")
        self.assertEqual(listed.effective_price_usd, 50.0)

        make_offer = client.normalize_card(
            {
                "tokenId": "222",
                "name": "BGS 9.5 Gem Mint 2022 One Piece Test #005 Queen",
                "askPriceInUSDT": "NO-ASK-PRICE",
                "rixPriceInUsd": "13480",
                "frontImageUrl": "https://example.com/2.jpg",
            },
            game_api="ONE_PIECE",
        )
        self.assertEqual(make_offer.status, "MAKE_OFFER")
        self.assertEqual(make_offer.effective_price_usd, 134.8)

    def test_root_env_overrides_placeholder_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root_env = Path(tmp) / ".env"
            root_env.write_text("PINECONE_API_KEY=pcsk_live_test_123\n", encoding="utf-8")
            with patch.dict(os.environ, {"PINECONE_API_KEY": "REPLACE_ME"}, clear=False):
                cur = os.environ.get("PINECONE_API_KEY", "").strip()
                api_main.load_dotenv(root_env, override=(not cur or cur == "REPLACE_ME"))
                self.assertEqual(os.environ["PINECONE_API_KEY"], "pcsk_live_test_123")

    def test_profile_persistence_archetype_and_reset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test_taste.db"
            with patch.object(storage, "DEFAULT_DB_PATH", db_path):
                client = TestClient(api_main.app)
                uid = "collector-test-uuid-1"

                # Initially empty
                r0 = client.get(f"/v1/profile/{uid}")
                self.assertEqual(r0.status_code, 200)
                self.assertEqual(r0.json()["totalActions"], 0)
                self.assertIsNone(r0.json()["collectorRead"])

                # 2 events -> still < 3, collectorRead stays None
                r1 = client.post(
                    f"/v1/profile/{uid}/event",
                    json={"eventType": "pull", "mood": "lonely", "tokenId": "t1", "game": "pokemon", "priceUsd": 42.0},
                )
                self.assertEqual(r1.status_code, 200)
                self.assertIsNone(r1.json()["collectorRead"])

                r2 = client.post(
                    f"/v1/profile/{uid}/event",
                    json={"eventType": "like", "mood": "lonely", "tokenId": "t1", "game": "pokemon", "priceUsd": 42.0, "gamePref": "all", "priorityPref": "artwork", "budgetPref": 150},
                )
                self.assertEqual(r2.status_code, 200)
                self.assertIsNone(r2.json()["collectorRead"])

                # 3rd event -> unlocks Lulu v0 collectorRead
                r3 = client.post(
                    f"/v1/profile/{uid}/event",
                    json={"eventType": "renaiss_click", "mood": "lonely", "tokenId": "t1", "game": "pokemon", "priceUsd": 42.0},
                )
                self.assertEqual(r3.status_code, 200)
                read = r3.json()["collectorRead"]
                self.assertIsNotNone(read)
                self.assertEqual(read["archetype"], "Midnight Purist")
                self.assertIn(read["grade"], ("A+", "A", "A-", "B+", "B"))
                self.assertTrue(read["oneLiner"])

                # GET restores saved ids & preferences
                restored = client.get(f"/v1/profile/{uid}").json()
                self.assertEqual(restored["likedIds"], ["t1"])
                self.assertEqual(restored["budgetPref"], 150.0)
                self.assertEqual(restored["totalActions"], 3)

                # DELETE clears on Reset Taste
                d = client.delete(f"/v1/profile/{uid}")
                self.assertEqual(d.status_code, 200)
                after_reset = client.get(f"/v1/profile/{uid}").json()
                self.assertEqual(after_reset["totalActions"], 0)
                self.assertEqual(after_reset["likedIds"], [])
                self.assertIsNone(after_reset["collectorRead"])

    def test_admin_summary_auth_and_digest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "test_admin.db"
            with patch.object(storage, "DEFAULT_DB_PATH", db_path), patch.dict(
                os.environ, {"ADMIN_KEY": "secret-admin-key"}, clear=False
            ):
                client = TestClient(api_main.app)

                # Unauthorized without or with bad key
                self.assertEqual(client.get("/v1/admin/summary").status_code, 401)
                self.assertEqual(
                    client.get("/v1/admin/summary", headers={"X-Admin-Key": "wrong"}).status_code,
                    401,
                )

                # Log events across 2 collectors
                client.post(
                    "/v1/profile/u1/event",
                    json={"eventType": "pull", "mood": "hyped", "tokenId": "cardA", "game": "pokemon", "priceUsd": 50.0},
                )
                client.post(
                    "/v1/profile/u1/event",
                    json={"eventType": "like", "mood": "hyped", "tokenId": "cardA", "game": "pokemon", "priceUsd": 50.0},
                )
                client.post(
                    "/v1/profile/u2/event",
                    json={"eventType": "like", "mood": "chill", "tokenId": "cardA", "game": "pokemon", "priceUsd": 50.0},
                )
                client.post(
                    "/v1/profile/u2/event",
                    json={"eventType": "pass", "mood": "chill", "tokenId": "cardB", "game": "one_piece", "priceUsd": 90.0},
                )
                client.post(
                    "/v1/profile/u2/event",
                    json={"eventType": "renaiss_click", "mood": "chill", "tokenId": "cardA", "game": "pokemon", "priceUsd": 50.0},
                )

                res = client.get(
                    "/v1/admin/summary",
                    headers={"X-Admin-Key": "secret-admin-key"},
                )
                self.assertEqual(res.status_code, 200)
                body = res.json()
                self.assertEqual(body["totalCollectors"], 2)
                self.assertEqual(body["totalPulls"], 1)
                self.assertEqual(body["totalRenaissClicks"], 1)
                self.assertEqual(body["saveVsPass"]["likes"], 2)
                self.assertEqual(body["saveVsPass"]["passes"], 1)
                self.assertEqual(body["topSavedCards"][0]["tokenId"], "cardA")
                self.assertEqual(body["topSavedCards"][0]["saves"], 2)

                subject, text_body, html_body = send_digest.format_digest(body)
                self.assertIn("2 Collectors", subject)
                self.assertIn("cardA", text_body)
                self.assertIn("RESŌNA", html_body)

    def test_image_proxy_caches_and_blocks_ssrf(self) -> None:
        from io import BytesIO
        from PIL import Image
        import image_cache

        buf = BytesIO()
        Image.new("RGB", (1200, 1200), color=(40, 120, 200)).save(buf, format="JPEG")
        sample_jpeg = buf.getvalue()

        class _FakeResp:
            content = sample_jpeg

            def raise_for_status(self) -> None:
                return None

        fetch_calls = 0

        class _FakeHttpClient:
            def get(self, url: str) -> _FakeResp:
                nonlocal fetch_calls
                if url == "https://cdn.example.com/card.jpg":
                    fetch_calls += 1
                return _FakeResp()

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = Path(tmpdir)
            with (
                patch.object(image_cache, "DEFAULT_CACHE_DIR", cache_dir),
                patch.object(image_cache, "_get_http_client", return_value=_FakeHttpClient()),
            ):
                image_cache._mem_cache.clear()
                client = TestClient(api_main.app)

                # SSRF protection blocks localhost / private IPs
                bad = client.get("/v1/image", params={"url": "http://127.0.0.1:8000/secret.jpg"})
                self.assertEqual(bad.status_code, 400)

                # First request fetches upstream and encodes smaller WebP
                r1 = client.get("/v1/image", params={"url": "https://cdn.example.com/card.jpg", "w": 640})
                self.assertEqual(r1.status_code, 200)
                self.assertEqual(r1.headers["content-type"], "image/webp")
                self.assertIn("immutable", r1.headers.get("cache-control", ""))
                self.assertEqual(fetch_calls, 1)
                self.assertLess(len(r1.content), len(sample_jpeg))

                # Second request hits memory cache with zero upstream fetches
                r2 = client.get("/v1/image", params={"url": "https://cdn.example.com/card.jpg", "w": 640})
                self.assertEqual(r2.status_code, 200)
                self.assertEqual(r2.content, r1.content)
                self.assertEqual(fetch_calls, 1)

    def test_pinecone_retry_recovers_and_returns_504_on_exhaustion(self) -> None:
        attempts = 0

        def flaky() -> str:
            nonlocal attempts
            attempts += 1
            if attempts < 2:
                raise TimeoutError("simulated read timeout")
            return "ok"

        with patch("time.sleep", return_value=None):
            self.assertEqual(api_main._pinecone_call_with_retry(flaky), "ok")
        self.assertEqual(attempts, 2)

        def always_timeout() -> str:
            raise TimeoutError("persistent timeout")

        with patch("time.sleep", return_value=None):
            with self.assertRaises(api_main.HTTPException) as ctx:
                api_main._pinecone_call_with_retry(always_timeout)
        self.assertEqual(ctx.exception.status_code, 504)

    def test_cors_config_normalizes_origins_and_preview_regex(self) -> None:
        origins, regex = api_main._build_cors_config(
            "https://resona-widget.vercel.app/, https://custom.example.com/ ",
            r"^https://resona-widget(-[a-z0-9-]+)?\.vercel\.app$",
        )
        self.assertEqual(
            origins,
            ["https://resona-widget.vercel.app", "https://custom.example.com"],
        )
        import re
        self.assertIsNotNone(re.match(regex, "http://localhost:5173"))
        self.assertIsNotNone(re.match(regex, "https://resona-widget-abc123.vercel.app"))
        self.assertIsNone(re.match(regex, "https://evil.example.com"))

    def test_storage_init_db_falls_back_on_unwritable_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fallback_db = Path(tmp) / "fallback_taste.db"
            unwritable = Path("/nonexistent_root_dir/resona_taste.db")
            with (
                patch.object(storage, "DEFAULT_DB_PATH", unwritable),
                patch.object(storage, "_FALLBACK_DB_PATH", fallback_db),
                patch.object(Path, "mkdir", side_effect=[PermissionError("read-only"), None]),
            ):
                storage.init_db()
                self.assertEqual(storage.DEFAULT_DB_PATH, fallback_db)


if __name__ == "__main__":
    unittest.main(verbosity=2)
