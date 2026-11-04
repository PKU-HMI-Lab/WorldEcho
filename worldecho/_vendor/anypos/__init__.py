"""Minimal AnyPos inference runtime. See THIRD_PARTY.md for source and changes."""

from pathlib import Path


def source_root() -> Path:
    return Path(__file__).resolve().parent
