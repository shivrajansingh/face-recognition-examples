"""Pure helpers for validating and formatting CLI inputs."""

from __future__ import annotations

import re

_PREFIX_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def parse_video_source(value: str) -> int | str:
    """Parse a webcam index (``"0"``) or keep a video file path as text."""
    text = str(value).strip()
    if not text:
        raise ValueError("Video source must be a camera index (for example 0) or a path to a video file.")
    if text.isdigit():
        return int(text)
    if text.startswith("-") and text[1:].isdigit():
        raise ValueError("Camera index must be zero or a positive integer.")
    return text


def display_name_from_stem(stem: str) -> str:
    """Turn a file name stem such as ``alex-morgan`` into ``Alex Morgan``."""
    words = [word for word in stem.replace("_", " ").replace("-", " ").split() if word]
    if not words:
        raise ValueError("Cannot build a display name from an empty file name.")
    return " ".join(word[:1].upper() + word[1:] for word in words)


def validate_output_prefix(prefix: str) -> str:
    """Validate the file name prefix used for saved face crops."""
    text = str(prefix).strip()
    if not text or not _PREFIX_PATTERN.match(text) or ".." in text:
        raise ValueError(
            "Output prefix must start with a letter or digit and contain only letters, digits, '.', '_' or '-'."
        )
    return text
