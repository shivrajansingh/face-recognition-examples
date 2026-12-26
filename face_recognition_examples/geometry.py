"""Pure helpers for face bounding boxes and frame scheduling.

Boxes use the ``(top, right, bottom, left)`` order returned by the
``face_recognition`` package. Nothing in this module needs dlib, OpenCV or
Pillow, so the helpers are cheap to unit test.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple


class Box(NamedTuple):
    """Face bounding box in pixel coordinates."""

    top: int
    right: int
    bottom: int
    left: int

    @property
    def width(self) -> int:
        return max(0, self.right - self.left)

    @property
    def height(self) -> int:
        return max(0, self.bottom - self.top)

    def as_dict(self) -> dict[str, int]:
        return {"top": self.top, "right": self.right, "bottom": self.bottom, "left": self.left}


def ensure_valid_box(box: Box) -> Box:
    """Raise ``ValueError`` if a box has no area."""
    if box.right <= box.left or box.bottom <= box.top:
        raise ValueError(f"Invalid face box (top, right, bottom, left) = {tuple(box)}")
    return box


def clamp_box(box: Box, width: int, height: int) -> Box:
    """Clip a box to the image bounds without changing its validity."""
    if width <= 0 or height <= 0:
        raise ValueError("Image dimensions must be positive integers.")
    return Box(
        top=min(max(int(box.top), 0), height),
        right=min(max(int(box.right), 0), width),
        bottom=min(max(int(box.bottom), 0), height),
        left=min(max(int(box.left), 0), width),
    )


def crop_box(box: Box, width: int, height: int) -> Box | None:
    """Return the box clipped to the image, or ``None`` if nothing remains."""
    clamped = clamp_box(box, width, height)
    if clamped.right <= clamped.left or clamped.bottom <= clamped.top:
        return None
    return clamped


def expand_box(box: Box, margin: int, width: int, height: int) -> Box | None:
    """Grow a box by ``margin`` pixels on every side and clip it to the image."""
    if margin < 0:
        raise ValueError("Margin must be zero or a positive integer.")
    expanded = Box(
        top=box.top - margin,
        right=box.right + margin,
        bottom=box.bottom + margin,
        left=box.left - margin,
    )
    return crop_box(expanded, width, height)


def scale_box(
    box: Box,
    factor: float,
    width: int | None = None,
    height: int | None = None,
) -> Box:
    """Scale a box by ``factor``, optionally clipping it to ``width`` x ``height``."""
    if factor <= 0:
        raise ValueError("Scale factor must be greater than zero.")
    scaled = Box(*(round(value * factor) for value in box))
    if width is not None and height is not None:
        return clamp_box(scaled, width, height)
    return scaled


def box_to_xyxy(box: Box) -> tuple[int, int, int, int]:
    """Convert to the ``(left, top, right, bottom)`` order used by Pillow."""
    return (box.left, box.top, box.right, box.bottom)


def sort_boxes(boxes: Sequence[Box], row_tolerance: int | None = None) -> list[Box]:
    """Sort face boxes in reading order: top-to-bottom rows, then left-to-right.

    ``row_tolerance`` controls how much vertical jitter is still treated as the
    same row. By default half of the median face height is used.
    """
    if not boxes:
        return []
    ordered = sorted(boxes, key=lambda box: (box.top, box.left))
    if row_tolerance is None:
        heights = sorted(box.height for box in ordered)
        row_tolerance = max(1, heights[len(heights) // 2] // 2)
    if row_tolerance < 0:
        raise ValueError("Row tolerance must be zero or a positive integer.")
    rows: list[list[Box]] = []
    for box in ordered:
        if rows and abs(box.top - rows[-1][0].top) <= row_tolerance:
            rows[-1].append(box)
        else:
            rows.append([box])
    return [box for row in rows for box in sorted(row, key=lambda item: item.left)]


def place_label(
    box: Box,
    label_size: tuple[int, int],
    image_size: tuple[int, int],
    gap: int = 4,
) -> tuple[int, int]:
    """Return the top-left corner for a label tag attached to ``box``.

    The tag is placed above the box when there is room, otherwise below it,
    and is always kept inside the image.
    """
    label_width, label_height = label_size
    image_width, image_height = image_size
    x = min(max(box.left, 0), max(0, image_width - label_width))
    y = box.top - label_height - gap
    if y < 0:
        y = box.bottom + gap
    y = min(max(y, 0), max(0, image_height - label_height))
    return x, y


def should_process_frame(frame_index: int, every_n: int) -> bool:
    """Return ``True`` for every ``every_n``-th frame, starting with frame 0."""
    if frame_index < 0:
        raise ValueError("Frame index must be zero or a positive integer.")
    if every_n < 1:
        raise ValueError("Frame interval must be one or greater.")
    return frame_index % every_n == 0
