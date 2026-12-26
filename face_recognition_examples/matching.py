"""Pure helpers for comparing face encodings.

The ``face_recognition`` package compares 128-number face encodings with a
Euclidean distance threshold (0.6 by default). These helpers implement that
rule in plain Python so the matching logic can be tested without dlib.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

DEFAULT_TOLERANCE = 0.6


@dataclass(frozen=True)
class MatchResult:
    """Outcome of comparing one encoding against a set of known faces."""

    label: str | None
    distance: float | None
    matched: bool
    tolerance: float


def validate_tolerance(tolerance: float) -> float:
    """Validate a distance tolerance and return it as a float."""
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
        raise TypeError("Tolerance must be a number between 0 and 1.")
    value = float(tolerance)
    if math.isnan(value) or not 0.0 < value <= 1.0:
        raise ValueError("Tolerance must be greater than 0 and at most 1.0.")
    return value


def euclidean_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Return the Euclidean distance between two equally sized encodings."""
    if len(a) != len(b):
        raise ValueError(f"Encoding sizes differ: {len(a)} != {len(b)}.")
    if not a:
        raise ValueError("Encodings must not be empty.")
    return math.dist([float(x) for x in a], [float(y) for y in b])


def nearest_match(
    encoding: Sequence[float],
    known: Mapping[str, Sequence[float]],
    tolerance: float = DEFAULT_TOLERANCE,
) -> MatchResult:
    """Find the closest known face and accept it when within ``tolerance``.

    Ties keep the first entry of ``known`` so results are deterministic.
    """
    tolerance = validate_tolerance(tolerance)
    if not known:
        raise ValueError("At least one known face encoding is required.")
    best_label: str | None = None
    best_distance = math.inf
    for label, candidate in known.items():
        distance = euclidean_distance(candidate, encoding)
        if distance < best_distance:
            best_distance = distance
            best_label = label
    if best_distance <= tolerance:
        return MatchResult(label=best_label, distance=best_distance, matched=True, tolerance=tolerance)
    return MatchResult(label=None, distance=best_distance, matched=False, tolerance=tolerance)
