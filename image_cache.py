"""Fast two-tier (memory + disk) WebP image proxy & prefetcher for card URLs."""

from __future__ import annotations

import hashlib
import ipaddress
import logging
import os
import socket
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from typing import Iterable, Optional
from urllib.parse import urlparse

import httpx
from PIL import Image

logger = logging.getLogger(__name__)

_API_DIR = Path(__file__).resolve().parent
DEFAULT_CACHE_DIR = Path(
    os.environ.get("RESONA_IMAGE_CACHE_DIR", str(_API_DIR / ".image_cache"))
)

ALLOWED_WIDTHS = (256, 480, 640, 900)
DEFAULT_WIDTH = 640
MAX_MEMORY_ITEMS = 256
WEBP_QUALITY = 82

_mem_cache: OrderedDict[str, bytes] = OrderedDict()
_mem_lock = threading.Lock()

_inflight: dict[str, threading.Event] = {}
_inflight_lock = threading.Lock()

_http_client: Optional[httpx.Client] = None
_http_lock = threading.Lock()

_prefetch_pool = ThreadPoolExecutor(max_workers=6, thread_name_prefix="img-prefetch")


def _get_http_client() -> httpx.Client:
    global _http_client
    if _http_client is None:
        with _http_lock:
            if _http_client is None:
                _http_client = httpx.Client(
                    timeout=httpx.Timeout(35.0, connect=10.0),
                    follow_redirects=True,
                    limits=httpx.Limits(
                        max_connections=24,
                        max_keepalive_connections=12,
                    ),
                    headers={
                        "User-Agent": "RESONA-ImageProxy/1.0",
                        "Accept": "image/avif,image/webp,image/jpeg,image/png,*/*",
                    },
                )
    return _http_client


def normalize_width(width: Optional[int]) -> int:
    """Snap requested width to a bounded set of cache-friendly buckets."""
    if width is None or width <= 0:
        return DEFAULT_WIDTH
    for bucket in ALLOWED_WIDTHS:
        if width <= bucket:
            return bucket
    return ALLOWED_WIDTHS[-1]


def validate_image_url(url: str) -> str:
    """Validate that url is an external http(s) URL (blocks SSRF to local/private IPs)."""
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Invalid image URL scheme or host.")

    host = parsed.hostname.lower()
    if host in ("localhost", "0.0.0.0") or host.endswith(".local"):
        raise ValueError("Local image hosts are not allowed.")

    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            raise ValueError("Private IP image hosts are not allowed.")
    except ValueError as exc:
        # Not a literal IP — resolve DNS only if needed, or reject explicit errors
        if "not allowed" in str(exc):
            raise
        try:
            resolved = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
            for _, _, _, _, sockaddr in resolved:
                ip_str = sockaddr[0]
                ip_obj = ipaddress.ip_address(ip_str)
                if (
                    ip_obj.is_private
                    or ip_obj.is_loopback
                    or ip_obj.is_link_local
                    or ip_obj.is_reserved
                ):
                    raise ValueError("Resolved private IP image host is not allowed.")
        except socket.gaierror:
            # Let the HTTP fetch handle DNS failures cleanly
            pass

    return cleaned


def _cache_key(url: str, width: int) -> str:
    return hashlib.sha256(f"{url}|w={width}".encode("utf-8")).hexdigest()


def _disk_path(key: str, cache_dir: Optional[Path] = None) -> Path:
    return (cache_dir or DEFAULT_CACHE_DIR) / f"{key}.webp"


def _mem_get(key: str) -> Optional[bytes]:
    with _mem_lock:
        data = _mem_cache.get(key)
        if data is not None:
            _mem_cache.move_to_end(key)
        return data


def _mem_put(key: str, data: bytes) -> None:
    with _mem_lock:
        _mem_cache[key] = data
        _mem_cache.move_to_end(key)
        while len(_mem_cache) > MAX_MEMORY_ITEMS:
            _mem_cache.popitem(last=False)


def _encode_webp(raw_bytes: bytes, target_width: int) -> bytes:
    with Image.open(BytesIO(raw_bytes)) as img:
        if img.mode not in ("RGB", "RGBA"):
            img = img.convert("RGBA" if "A" in img.getbands() else "RGB")
        if max(img.size) > target_width:
            img.thumbnail((target_width, target_width), Image.Resampling.BILINEAR)
        out = BytesIO()
        img.save(out, format="WEBP", quality=WEBP_QUALITY, method=2)
        return out.getvalue()


def get_optimized_image(
    url: str,
    width: Optional[int] = None,
    cache_dir: Optional[Path] = None,
) -> bytes:
    """Return optimized WebP bytes from memory, disk, or upstream fetch."""
    target_dir = cache_dir or DEFAULT_CACHE_DIR
    validated_url = validate_image_url(url)
    target_w = normalize_width(width)
    key = _cache_key(validated_url, target_w)

    # 1. Fast path: in-memory LRU
    cached = _mem_get(key)
    if cached is not None:
        return cached

    # 2. Disk cache
    disk_file = _disk_path(key, target_dir)
    if disk_file.exists():
        data = disk_file.read_bytes()
        _mem_put(key, data)
        return data

    # 3. Deduplicate concurrent upstream fetches for the same (url, width)
    is_leader = False
    with _inflight_lock:
        event = _inflight.get(key)
        if event is None:
            event = threading.Event()
            _inflight[key] = event
            is_leader = True

    if not is_leader:
        event.wait(timeout=36.0)
        cached = _mem_get(key)
        if cached is not None:
            return cached
        if disk_file.exists():
            data = disk_file.read_bytes()
            _mem_put(key, data)
            return data
        # If the leader failed, fall through and try one direct fetch instead of failing immediately

    try:
        client = _get_http_client()
        resp = client.get(validated_url)
        resp.raise_for_status()
        webp_bytes = _encode_webp(resp.content, target_w)

        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            tmp_file = disk_file.with_suffix(".webp.tmp")
            tmp_file.write_bytes(webp_bytes)
            tmp_file.replace(disk_file)
        except OSError as exc:
            logger.warning("Disk image cache write skipped for %s: %s", target_dir, exc)
        _mem_put(key, webp_bytes)
        return webp_bytes
    finally:
        with _inflight_lock:
            done_event = _inflight.pop(key, None)
            if done_event is not None:
                done_event.set()


def _prefetch_one(url: str, width: int) -> None:
    try:
        get_optimized_image(url, width=width)
    except Exception as exc:
        logger.debug("Prefetch skipped for %s: %s", url, exc)


def prefetch_images(urls: Iterable[str], width: int = DEFAULT_WIDTH) -> None:
    """Warm memory + disk image cache in the background without blocking /v1/discover."""
    if os.environ.get("RESONA_DISABLE_IMAGE_PREFETCH") == "1":
        return
    target_w = normalize_width(width)
    seen: set[str] = set()
    for raw_url in urls:
        url = (raw_url or "").strip()
        if not url or url in seen or not url.startswith(("http://", "https://")):
            continue
        seen.add(url)
        key = _cache_key(url, target_w)
        if _mem_get(key) is not None or _disk_path(key).exists():
            continue
        _prefetch_pool.submit(_prefetch_one, url, target_w)
