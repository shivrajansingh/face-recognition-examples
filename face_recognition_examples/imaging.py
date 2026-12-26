"""Pillow helpers for loading, annotating, cropping and saving images."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .backend import DetectedFace
from .geometry import Box, box_to_xyxy, crop_box, expand_box, place_label

UNKNOWN_LABEL = "Unknown"

_NEUTRAL_COLOR = (255, 196, 0)
_MATCH_COLOR = (34, 150, 94)
_UNKNOWN_COLOR = (214, 69, 69)
_DARK_TEXT = (20, 20, 20)
_LIGHT_TEXT = (255, 255, 255)
_NOTE_BACKGROUND = (17, 24, 39)

_OUTPUT_FORMATS = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG",
    ".bmp": "BMP",
    ".webp": "WEBP",
}


def load_font(size: int) -> ImageFont.ImageFont:
    """Load Pillow's built-in scalable font, falling back for older Pillow releases."""
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def load_rgb(path: Path) -> Image.Image:
    """Open an image file as an independent RGB image."""
    with Image.open(path) as image:
        return image.convert("RGB")


def save_rgb(image: Image.Image, path: Path) -> Path:
    """Save an image, creating parent folders and choosing the format from the extension."""
    destination = Path(path)
    suffix = destination.suffix.lower()
    if suffix not in _OUTPUT_FORMATS:
        supported = ", ".join(sorted(_OUTPUT_FORMATS))
        raise ValueError(f"Unsupported output image extension '{suffix or '(none)'}'. Use one of: {supported}.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    image_format = _OUTPUT_FORMATS[suffix]
    if image_format in {"JPEG", "WEBP"}:
        rgb.save(destination, format=image_format, quality=92)
    else:
        rgb.save(destination, format=image_format)
    return destination


def crop_face(image: Image.Image, box: Box, margin: int = 0) -> Image.Image | None:
    """Crop a face from ``image``, optionally growing the box and clipping to the image."""
    width, height = image.size
    region = expand_box(box, margin, width, height) if margin else crop_box(box, width, height)
    if region is None:
        return None
    return image.crop(box_to_xyxy(region))


def _text_metrics(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> tuple[int, int, int, int]:
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    return right - left, bottom - top, left, top


def _fit_font(
    draw: ImageDraw.ImageDraw,
    text: str,
    max_width: int,
    max_size: int,
    min_size: int = 9,
) -> ImageFont.ImageFont:
    size = max(min_size, max_size)
    font = load_font(size)
    while size > min_size:
        width, _, _, _ = _text_metrics(draw, text, font)
        if width <= max_width:
            break
        size -= 1
        font = load_font(size)
    return font


def draw_detections(
    image: Image.Image,
    faces: Sequence[DetectedFace],
    note: str | None = None,
    show_distance: bool = True,
) -> Image.Image:
    """Return a copy of ``image`` with face boxes, labels and an optional footer note."""
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    short_side = min(width, height)
    font = load_font(max(13, min(26, short_side // 22)))
    line_width = max(2, short_side // 220)
    padding = max(4, short_side // 150)

    for face in faces:
        if face.label is None and face.distance is None:
            color, text_color = _NEUTRAL_COLOR, _DARK_TEXT
        elif face.label is None:
            color, text_color = _UNKNOWN_COLOR, _LIGHT_TEXT
        else:
            color, text_color = _MATCH_COLOR, _LIGHT_TEXT

        draw.rectangle(box_to_xyxy(face.box), outline=color, width=line_width)

        label = face.label or UNKNOWN_LABEL
        text = f"{label} ({face.distance:.2f})" if show_distance and face.distance is not None else label
        text_width, text_height, offset_x, offset_y = _text_metrics(draw, text, font)
        tag_width = text_width + padding * 2
        tag_height = text_height + padding * 2
        x, y = place_label(face.box, (tag_width, tag_height), (width, height), gap=padding)
        draw.rectangle((x, y, x + tag_width - 1, y + tag_height - 1), fill=color)
        draw.text((x + padding - offset_x, y + padding - offset_y), text, fill=text_color, font=font)

    if note:
        note_font = _fit_font(draw, note, max(40, width - padding * 4), max(12, min(18, short_side // 30)))
        text_width, text_height, offset_x, offset_y = _text_metrics(draw, note, note_font)
        strip_height = text_height + padding * 3
        strip_top = height - strip_height
        draw.rectangle((0, strip_top, width, height), fill=_NOTE_BACKGROUND)
        text_x = max(padding * 2, (width - text_width) // 2) - offset_x
        text_y = strip_top + (strip_height - text_height) // 2 - offset_y
        draw.text((text_x, text_y), note, fill=_LIGHT_TEXT, font=note_font)

    return canvas
