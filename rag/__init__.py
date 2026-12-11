"""Retrieval-augmented question answering over SEC filings and company news (SWE402 Task 2c)."""
import os

# Haystack sends anonymous usage telemetry by default; this project keeps it off.
os.environ.setdefault("HAYSTACK_TELEMETRY_ENABLED", "False")
