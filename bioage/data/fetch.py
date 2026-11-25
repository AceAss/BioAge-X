"""Verified downloads with a checksum manifest.

Design rules:
  * HTTPS only (plain HTTP is allowed solely for localhost, which the tests use).
  * Files are written to ``<name>.part`` and renamed only after validation.
  * Every file's SHA-256 and size are recorded in ``<raw>/manifest.json``. On later runs
    a file whose checksum still matches the manifest is reused (offline-friendly), and a
    refresh that returns different bytes is reported instead of silently accepted.
  * No archive is ever extracted by this module.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Optional
from urllib.parse import urlparse

from bioage import __version__
from bioage.data.schema import utc_now
from bioage.utils.logger import get_logger

logger = get_logger("bioage.data.fetch")

USER_AGENT = f"BioAge-X/{__version__} (research software; polite downloader)"
MAX_BYTES_DEFAULT = 6 * 1024**3
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}

Progress = Callable[[str, Optional[float]], None]


class FetchError(RuntimeError):
    """A download failed, was refused, or did not validate."""


@dataclass
class FileRecord:
    name: str
    url: str
    sha256: str
    bytes: int
    retrieved_at: str
    cached: bool = False
    path: str = ""

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d.pop("path", None)
        return d


def sha256_file(path: Path | str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def url_allowed(url: str) -> bool:
    p = urlparse(url)
    if p.scheme == "https":
        return bool(p.hostname)
    return p.scheme == "http" and (p.hostname or "") in _LOCAL_HOSTS


# ------------------------------------------------------------------ validators
def validate_xpt(path: Path) -> None:
    """SAS transport files start with a fixed 80-character library header record."""
    with open(path, "rb") as fh:
        head = fh.read(80)
    if not head.startswith(b"HEADER RECORD*******LIBRARY HEADER RECORD"):
        raise FetchError(f"{Path(path).name} is not a SAS transport (XPT) file (server may have returned an HTML page).")


def validate_gzip(path: Path) -> None:
    with open(path, "rb") as fh:
        if fh.read(2) != b"\x1f\x8b":
            raise FetchError(f"{Path(path).name} is not a gzip file.")


# -------------------------------------------------------------------- download
def download_file(
    url: str,
    dest: Path,
    *,
    timeout: float = 60.0,
    retries: int = 3,
    max_bytes: int = MAX_BYTES_DEFAULT,
    validator: Optional[Callable[[Path], None]] = None,
    progress: Optional[Progress] = None,
) -> FileRecord:
    if not url_allowed(url):
        raise FetchError(f"Refusing to download from {url!r}: only HTTPS URLs are allowed.")
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    last_err: Optional[BaseException] = None

    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (scheme checked above)
                total_hdr = resp.headers.get("Content-Length")
                total = int(total_hdr) if total_hdr and total_hdr.isdigit() else None
                if total is not None and total > max_bytes:
                    raise FetchError(f"Remote file is {total} bytes, above the {max_bytes} byte limit.")
                h = hashlib.sha256()
                n = 0
                with open(tmp, "wb") as out:
                    while True:
                        block = resp.read(1 << 20)
                        if not block:
                            break
                        n += len(block)
                        if n > max_bytes:
                            raise FetchError(f"Download exceeded the {max_bytes} byte limit.")
                        h.update(block)
                        out.write(block)
                        if progress and total:
                            progress(f"Downloading {dest.name}", n / total)
            if n == 0:
                raise FetchError("Server returned an empty file.")
            if validator is not None:
                validator(tmp)
            os.replace(tmp, dest)
            return FileRecord(name=dest.name, url=url, sha256=h.hexdigest(), bytes=n,
                              retrieved_at=utc_now(), path=str(dest))
        except urllib.error.HTTPError as e:
            tmp.unlink(missing_ok=True)
            if 400 <= e.code < 500:
                raise FetchError(f"HTTP {e.code} for {url}") from e
            last_err = e
        except FetchError:
            tmp.unlink(missing_ok=True)
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
            tmp.unlink(missing_ok=True)
            last_err = e
        if attempt < retries:
            time.sleep(min(2 ** attempt, 10))
    raise FetchError(f"Could not download {url} after {retries} attempts: {last_err}")


# -------------------------------------------------------------------- manifest
class Manifest:
    """JSON ledger of downloaded files: relative path -> url, sha256, bytes, retrieved_at."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.path = self.root / "manifest.json"
        self.files: Dict[str, Dict[str, object]] = {}
        if self.path.exists():
            try:
                self.files = json.loads(self.path.read_text()).get("files", {})
            except json.JSONDecodeError:
                logger.warning("manifest.json is unreadable; starting a fresh ledger.")

    def save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"files": self.files}, indent=2, sort_keys=True))
        os.replace(tmp, self.path)

    def record(self, rel: str, rec: FileRecord) -> None:
        previous = self.files.get(rel)
        entry = rec.to_dict()
        if previous and previous.get("sha256") != rec.sha256:
            entry["previous_sha256"] = previous.get("sha256")
        self.files[rel] = entry
        self.save()


def fetch_to_raw(
    url: str,
    rel_path: str,
    raw_root: Path,
    *,
    validator: Optional[Callable[[Path], None]] = None,
    refresh: bool = False,
    progress: Optional[Progress] = None,
    timeout: float = 60.0,
) -> FileRecord:
    """Download ``url`` to ``<raw_root>/<rel_path>`` unless a verified copy already exists."""
    raw_root = Path(raw_root)
    dest = raw_root / rel_path
    manifest = Manifest(raw_root)
    entry = manifest.files.get(rel_path)

    if dest.exists() and not refresh:
        digest = sha256_file(dest)
        if entry is None or entry.get("sha256") == digest:
            if validator is not None:
                validator(dest)
            rec = FileRecord(name=dest.name, url=url, sha256=digest, bytes=dest.stat().st_size,
                             retrieved_at=str((entry or {}).get("retrieved_at") or utc_now()),
                             cached=True, path=str(dest))
            if entry is None:
                manifest.record(rel_path, rec)
            return rec
        logger.warning("%s differs from the checksum in manifest.json; re-downloading.", rel_path)

    rec = download_file(url, dest, validator=validator, progress=progress, timeout=timeout)
    if entry and entry.get("sha256") != rec.sha256:
        logger.warning("Upstream content for %s changed since it was first downloaded.", rel_path)
    manifest.record(rel_path, rec)
    return rec
