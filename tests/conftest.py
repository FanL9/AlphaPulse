"""Tests never write to the real job and alert registry, and never wait for free memory."""
import os
import tempfile
from pathlib import Path

_cache = Path(__file__).parents[1] / ".pytest_cache"
_cache.mkdir(exist_ok=True)
os.environ["ALPHAPULSE_OPS_DB"] = str(Path(tempfile.mkdtemp(prefix="ops_", dir=_cache)) / "ops.db")
os.environ["ALPHAPULSE_MEMORY_GATE"] = "0"
