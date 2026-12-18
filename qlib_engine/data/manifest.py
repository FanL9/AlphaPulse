"""Dataset manifest, content versioning, and survivorship bias disclosure for Qlib US data."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from qlib_engine import config as C


@dataclass
class DatasetManifest:
    data_version: str
    updated_at: str
    provider_uri: str
    region: str
    freq: str
    start_date: str
    end_date: str
    trading_days: int
    total_instruments: int
    equity_instruments: int
    benchmark: str
    fields: list[str]
    source_files: dict[str, str]
    corporate_actions: dict[str, Any]
    late_listing_tickers: dict[str, dict[str, Any]]
    survivorship_bias: dict[str, Any] = field(default_factory=lambda: dict(C.SURVIVORSHIP_BIAS_DISCLOSURE))
    last_sync_mode: str = "full"
    last_sync_details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_data_version(
    start_date: str,
    end_date: str,
    trading_days: int,
    instruments_signature: str,
    checksum_bytes: bytes,
) -> str:
    h = hashlib.sha256()
    h.update(f"{start_date}|{end_date}|{trading_days}|".encode("utf-8"))
    h.update(instruments_signature.encode("utf-8"))
    h.update(checksum_bytes)
    short = h.hexdigest()[:12]
    return f"us-tiingo-{end_date.replace('-', '')}-{short}"


def save_manifest(manifest: DatasetManifest, path: Path = C.QLIB_MANIFEST_FILE) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_manifest(path: Path = C.QLIB_MANIFEST_FILE) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
