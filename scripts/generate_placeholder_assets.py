#!/usr/bin/env python3
"""Generate the synthetic placeholder avatars and demo manifest.

Every image produced by this script is a flat, procedurally drawn cartoon
avatar. No photographs, real faces or biometric data are used. The script is
deterministic, so re-running it recreates the same files.

Usage:
    python scripts/generate_placeholder_assets.py
    python scripts/generate_placeholder_assets.py --output-dir path/to/demo
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from face_recognition_examples.geometry import Box, clamp_box, ensure_valid_box
from face_recognition_examples.imaging import load_font

SUPERSAMPLE = 2
PORTRAIT_SIZE = (256, 256)
GROUP_SIZE = (720, 420)
PORTRAIT_TAG = "SYNTHETIC AVATAR"
PORTRAIT_CAPTION = "NOT A REAL PERSON - GENERATED PLACEHOLDER"
GROUP_CAPTION = "SYNTHETIC AVATARS - PROCEDURALLY GENERATED, NOT REAL PEOPLE"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "face_recognition_examples" / "assets" / "demo"

MANIFEST_NOTICE = (
    "Every image in this folder is a procedurally generated synthetic avatar. "
    "No real people, photographs or biometric data are included. Demo mode reads "
    "face boxes and identities from this manifest, so its detections are simulated."
)


@dataclass(frozen=True)
class AvatarStyle:
    skin: str
    skin_shadow: str
    hair: str
    brow: str
    hair_style: str
    shirt: str
    glasses: bool = False
    glasses_color: str = "#2B2B33"
    mouth: str = "#8C3F3F"


ALEX = AvatarStyle(
    skin="#EDB98A",
    skin_shadow="#D99C6B",
    hair="#3B2A20",
    brow="#2A1D16",
    hair_style="short",
    shirt="#2F6FED",
    glasses=True,
)
JORDAN = AvatarStyle(
    skin="#C68642",
    skin_shadow="#A96D30",
    hair="#1C1714",
    brow="#14100E",
    hair_style="curly",
    shirt="#2E9E6B",
)
SAM = AvatarStyle(
    skin="#F1C27D",
    skin_shadow="#D9A45E",
    hair="#8A4B2A",
    brow="#6E3A1F",
    hair_style="long",
    shirt="#C8556E",
)
STRANGER = AvatarStyle(
    skin="#9C6B4E",
    skin_shadow="#82563C",
    hair="#C9C4BD",
    brow="#8F8A84",
    hair_style="short",
    shirt="#6C5CE7",
    glasses=True,
    glasses_color="#3B3B98",
)
ALEX_LOOKUP = replace(ALEX, shirt="#3A7BD5")


def draw_avatar(draw: ImageDraw.ImageDraw, cx: float, cy: float, scale: float, style: AvatarStyle, ss: int) -> None:
    """Draw one flat cartoon avatar with its head centred on (cx, cy)."""

    def x(value: float) -> float:
        return (cx + value * scale) * ss

    def y(value: float) -> float:
        return (cy + value * scale) * ss

    def w(value: float) -> int:
        return max(1, round(value * scale * ss))

    def bbox(x0: float, y0: float, x1: float, y1: float) -> list[float]:
        return [x(x0), y(y0), x(x1), y(y1)]

    if style.hair_style == "long":
        draw.rounded_rectangle(bbox(-66, -40, 66, 92), radius=w(36), fill=style.hair)
    elif style.hair_style == "curly":
        for ox, oy, radius in [
            (-46, -30, 24),
            (46, -30, 24),
            (-36, -52, 22),
            (36, -52, 22),
            (-12, -58, 22),
            (12, -58, 22),
            (0, -42, 28),
            (-56, -6, 16),
            (56, -6, 16),
        ]:
            draw.ellipse(bbox(ox - radius, oy - radius, ox + radius, oy + radius), fill=style.hair)
    elif style.hair_style == "bun":
        draw.ellipse(bbox(-24, -106, 24, -58), fill=style.hair)

    draw.rounded_rectangle(bbox(-18, 44, 18, 104), radius=w(14), fill=style.skin_shadow)
    draw.rounded_rectangle(bbox(-78, 92, 78, 270), radius=w(40), fill=style.shirt)
    draw.polygon([(x(-20), y(93)), (x(20), y(93)), (x(0), y(128))], fill=style.skin_shadow)

    for sign in (-1, 1):
        draw.ellipse(bbox(sign * 50 - 9, -14, sign * 50 + 9, 14), fill=style.skin_shadow)

    draw.ellipse(bbox(-50, -60, 50, 64), fill=style.skin)

    if style.hair_style == "curly":
        for ox, oy, radius in [(-32, -40, 15), (-11, -38, 16), (11, -38, 16), (32, -40, 15), (-45, -28, 13), (45, -28, 13)]:
            draw.ellipse(bbox(ox - radius, oy - radius, ox + radius, oy + radius), fill=style.hair)
    else:
        draw.pieslice(bbox(-50, -72, 50, -14), start=180, end=360, fill=style.hair)
        if style.hair_style in {"short", "bun"}:
            for sign in (-1, 1):
                draw.ellipse(bbox(sign * 49 - 7, -42, sign * 49 + 7, -8), fill=style.hair)
        elif style.hair_style == "long":
            for sign in (-1, 1):
                draw.rounded_rectangle(bbox(sign * 57 - 11, -28, sign * 57 + 11, 86), radius=w(11), fill=style.hair)

    draw.line([(x(-32), y(-19)), (x(-12), y(-23))], fill=style.brow, width=w(3.2))
    draw.line([(x(12), y(-23)), (x(32), y(-19))], fill=style.brow, width=w(3.2))

    for sign in (-1, 1):
        ex = sign * 20
        draw.ellipse(bbox(ex - 10, -15, ex + 10, -3), fill="#FFFFFF", outline=style.brow, width=w(1.2))
        draw.ellipse(bbox(ex - 4.4, -13.4, ex + 4.4, -4.6), fill="#2B2320")
        draw.ellipse(bbox(ex - 2.4, -12.2, ex - 0.6, -10.4), fill="#FFFFFF")

    if style.glasses:
        for sign in (-1, 1):
            ex = sign * 20
            draw.rounded_rectangle(
                bbox(ex - 16, -18, ex + 16, 2),
                radius=w(9),
                outline=style.glasses_color,
                width=w(2.2),
            )
        draw.line([(x(-4), y(-9)), (x(4), y(-9))], fill=style.glasses_color, width=w(2.2))
        draw.line([(x(-36), y(-9)), (x(-50), y(-11))], fill=style.glasses_color, width=w(2.2))
        draw.line([(x(36), y(-9)), (x(50), y(-11))], fill=style.glasses_color, width=w(2.2))

    draw.line([(x(0), y(-6)), (x(-5), y(9)), (x(3), y(11))], fill=style.skin_shadow, width=w(2.6), joint="curve")
    draw.arc(bbox(-20, 12, 20, 38), start=15, end=165, fill=style.mouth, width=w(3.4))


def annotation_box(cx: float, cy: float, scale: float, width: int, height: int) -> Box:
    """Bounding box around the synthetic head and hair, clipped to the canvas."""
    box = Box(
        top=round(cy - 80 * scale),
        right=round(cx + 74 * scale),
        bottom=round(cy + 74 * scale),
        left=round(cx - 74 * scale),
    )
    return ensure_valid_box(clamp_box(box, width, height))


def _fit_font(draw: ImageDraw.ImageDraw, text: str, max_width: int, max_size: int, min_size: int = 8):
    size = max_size
    font = load_font(size)
    while size > min_size:
        left, _, right, _ = draw.textbbox((0, 0), text, font=font)
        if right - left <= max_width:
            break
        size -= 1
        font = load_font(size)
    return font


def add_top_tag(image: Image.Image, text: str) -> None:
    draw = ImageDraw.Draw(image)
    font = _fit_font(draw, text, image.width - 24, 11)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    tag_width, tag_height = right - left + 14, bottom - top + 8
    draw.rounded_rectangle((8, 8, 8 + tag_width, 8 + tag_height), radius=6, fill=(17, 24, 39))
    draw.text((8 + 7 - left, 8 + 4 - top), text, fill=(255, 255, 255), font=font)


def add_bottom_caption(image: Image.Image, text: str, strip_height: int = 26, max_font: int = 11) -> None:
    draw = ImageDraw.Draw(image)
    font = _fit_font(draw, text, image.width - 20, max_font)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    text_width, text_height = right - left, bottom - top
    strip_top = image.height - strip_height
    draw.rectangle((0, strip_top, image.width, image.height), fill=(17, 24, 39))
    draw.text(
        ((image.width - text_width) // 2 - left, strip_top + (strip_height - text_height) // 2 - top),
        text,
        fill=(255, 255, 255),
        font=font,
    )


def render_portrait(style: AvatarStyle, background: str, accent: str) -> tuple[Image.Image, Box]:
    width, height = PORTRAIT_SIZE
    image = Image.new("RGB", (width * SUPERSAMPLE, height * SUPERSAMPLE), background)
    draw = ImageDraw.Draw(image)
    draw.ellipse(
        [(128 - 96) * SUPERSAMPLE, (116 - 104) * SUPERSAMPLE, (128 + 96) * SUPERSAMPLE, (116 + 96) * SUPERSAMPLE],
        fill=accent,
    )
    draw_avatar(draw, 128, 116, 1.0, style, SUPERSAMPLE)
    result = image.resize(PORTRAIT_SIZE, Image.Resampling.LANCZOS)
    add_top_tag(result, PORTRAIT_TAG)
    add_bottom_caption(result, PORTRAIT_CAPTION)
    return result, annotation_box(128, 116, 1.0, width, height)


def render_group(
    placements: list[tuple[str | None, AvatarStyle, float, float, float]],
    background: str,
    accents: list[str],
) -> tuple[Image.Image, list[dict[str, object]]]:
    width, height = GROUP_SIZE
    image = Image.new("RGB", (width * SUPERSAMPLE, height * SUPERSAMPLE), background)
    draw = ImageDraw.Draw(image)
    shapes = [(24, 30, 250, 256), (468, 44, 700, 276), (296, 150, 432, 286)]
    for (x0, y0, x1, y1), color in zip(shapes, accents):
        draw.ellipse([x0 * SUPERSAMPLE, y0 * SUPERSAMPLE, x1 * SUPERSAMPLE, y1 * SUPERSAMPLE], fill=color)
    for _, style, cx, cy, scale in placements:
        draw_avatar(draw, cx, cy, scale, style, SUPERSAMPLE)
    result = image.resize(GROUP_SIZE, Image.Resampling.LANCZOS)
    add_bottom_caption(result, GROUP_CAPTION, strip_height=34, max_font=15)
    faces = [
        {"label": label, "box": annotation_box(cx, cy, scale, width, height).as_dict()}
        for label, _, cx, cy, scale in placements
    ]
    return result, faces


def generate(output_dir: Path) -> list[Path]:
    output_dir = Path(output_dir)
    written: list[Path] = []

    def save(relative: str, image: Image.Image) -> None:
        destination = output_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        image.save(destination, format="PNG", optimize=True)
        written.append(destination)

    known_specs = [
        ("alex-morgan", "Alex Morgan", ALEX, "#E8F1FF", "#D3E3FB"),
        ("jordan-lee", "Jordan Lee", JORDAN, "#E7F7EE", "#CDEEDB"),
        ("sam-rivera", "Sam Rivera", SAM, "#FFF0F3", "#FBD9E1"),
    ]
    known_entries = []
    for slug, name, style, background, accent in known_specs:
        image, box = render_portrait(style, background, accent)
        relative = f"known/{slug}.png"
        save(relative, image)
        known_entries.append({"id": slug, "name": name, "path": relative, "box": box.as_dict()})

    unknown_specs = [
        ("alex-lookup", "Alex Morgan", ALEX_LOOKUP, "#FFF5E1", "#FBE4B8"),
        ("stranger", None, STRANGER, "#F1ECFF", "#DED3FB"),
    ]
    unknown_entries = []
    for slug, name, style, background, accent in unknown_specs:
        image, box = render_portrait(style, background, accent)
        relative = f"unknown/{slug}.png"
        save(relative, image)
        unknown_entries.append({"id": slug, "name": name, "path": relative, "box": box.as_dict()})

    team_image, team_faces = render_group(
        [
            ("Alex Morgan", ALEX, 130, 162, 0.95),
            ("Jordan Lee", JORDAN, 360, 156, 0.97),
            (None, STRANGER, 590, 164, 0.94),
        ],
        "#ECF1F8",
        ["#DCE6F4", "#D3E0F0", "#E3EAF4"],
    )
    save("groups/team.png", team_image)

    huddle_image, huddle_faces = render_group(
        [
            ("Sam Rivera", SAM, 130, 166, 0.92),
            ("Alex Morgan", ALEX, 360, 152, 0.98),
            ("Jordan Lee", JORDAN, 592, 166, 0.92),
        ],
        "#EEF4EB",
        ["#DAE8D3", "#D2E2CA", "#E2ECDD"],
    )
    save("groups/huddle.png", huddle_image)

    manifest = {
        "notice": MANIFEST_NOTICE,
        "generator": "scripts/generate_placeholder_assets.py",
        "identities": ["Alex Morgan", "Jordan Lee", "Sam Rivera"],
        "known": known_entries,
        "unknown": unknown_entries,
        "groups": [
            {"id": "team", "path": "groups/team.png", "faces": team_faces},
            {"id": "huddle", "path": "groups/huddle.png", "faces": huddle_faces},
        ],
        "video_frames": ["groups/team.png", "groups/huddle.png"],
    }
    manifest_path = output_dir / "annotations.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    written.append(manifest_path)
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate synthetic placeholder avatars and the demo manifest (no real photos are used)."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Folder to write the demo assets into (default: {DEFAULT_OUTPUT_DIR}).",
    )
    args = parser.parse_args(argv)
    written = generate(args.output_dir)
    print(f"Wrote {len(written)} synthetic demo asset(s) to {args.output_dir}:")
    for path in written:
        print(f"  - {path.relative_to(args.output_dir).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
