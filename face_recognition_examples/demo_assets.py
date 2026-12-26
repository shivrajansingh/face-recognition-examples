"""Locations of the bundled synthetic demo avatars."""

from __future__ import annotations

from pathlib import Path

DEMO_NOTE = "DEMO: synthetic avatars, simulated detections (not real face recognition)"


def default_demo_dir() -> Path:
    """Return the folder holding the generated demo images and manifest."""
    return Path(__file__).resolve().parent / "assets" / "demo"


def default_known_dir() -> Path:
    return default_demo_dir() / "known"


def default_unknown_dir() -> Path:
    return default_demo_dir() / "unknown"


def default_group_dir() -> Path:
    return default_demo_dir() / "groups"
