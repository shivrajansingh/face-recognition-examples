"""Face detection backends.

Two backends share one small interface:

* ``FaceRecognitionBackend`` runs real detection and encoding with the optional
  ``face_recognition`` package (dlib). It is imported lazily so the rest of the
  project works without the heavy computer-vision dependencies.
* ``ManifestBackend`` powers ``--demo`` mode. It reads face boxes, identities
  and synthetic identity vectors from ``assets/demo/annotations.json`` and
  never analyzes a real photo.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from PIL import Image

from .demo_assets import default_demo_dir
from .geometry import Box, crop_box
from .inputs import display_name_from_stem
from .matching import DEFAULT_TOLERANCE, MatchResult, nearest_match

SUPPORTED_IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})

CV_INSTALL_HINT = (
    "Install the optional computer-vision extras with: pip install -r requirements-cv.txt\n"
    "Or try the bundled offline demo (synthetic avatars, no dlib needed): "
    "python -m face_recognition_examples demo"
)


class BackendError(RuntimeError):
    """Raised when a backend cannot complete an operation."""


class MissingDependencyError(BackendError):
    """Raised when an optional computer-vision dependency is not installed."""


@dataclass(frozen=True)
class DetectedFace:
    """A located face plus its encoding and optional identification result."""

    box: Box
    encoding: tuple[float, ...]
    label: str | None = None
    distance: float | None = None

    @property
    def matched(self) -> bool:
        return self.label is not None

    def with_match(self, result: MatchResult) -> DetectedFace:
        return replace(self, label=result.label, distance=result.distance)


class FaceBackend(ABC):
    """Common interface for real and simulated face backends."""

    name: str = "unknown"
    simulated: bool = False

    def preflight(self) -> None:
        """Check that the backend can run before opening cameras or files."""

    def resolve_image(self, image_path: Path) -> Path:
        path = Path(image_path)
        if not path.is_file():
            raise BackendError(f"Image file not found: {path}")
        return path.resolve()

    @abstractmethod
    def scan(self, image_path: Path) -> list[DetectedFace]:
        """Locate faces and return boxes with encodings; labels stay unset."""

    def identify(
        self,
        image_path: Path,
        known: Mapping[str, Sequence[float]],
        tolerance: float = DEFAULT_TOLERANCE,
    ) -> list[DetectedFace]:
        """Locate every face in an image and match it against ``known`` faces."""
        faces = self.scan(image_path)
        return [face.with_match(nearest_match(face.encoding, known, tolerance)) for face in faces]


def _import_face_recognition() -> Any:
    try:
        import face_recognition  # type: ignore[import-not-found]
    except ImportError as exc:
        raise MissingDependencyError(
            "Real face detection needs the optional 'face_recognition' package (which depends on dlib).\n"
            f"{CV_INSTALL_HINT}"
        ) from exc
    return face_recognition


class FaceRecognitionBackend(FaceBackend):
    """Real backend powered by the optional ``face_recognition`` package."""

    name = "face_recognition (dlib)"
    simulated = False

    def preflight(self) -> None:
        _import_face_recognition()
        try:
            import numpy  # noqa: F401  # type: ignore[import-not-found]
        except ImportError as exc:
            raise MissingDependencyError(
                "NumPy is required for real face detection. Install NumPy or the computer-vision extras.\n"
                f"{CV_INSTALL_HINT}"
            ) from exc

    def scan(self, image_path: Path) -> list[DetectedFace]:
        face_recognition = _import_face_recognition()
        path = self.resolve_image(image_path)
        try:
            image = face_recognition.load_image_file(str(path))
        except Exception as exc:  # Pillow/dlib raise several unrelated error types
            raise BackendError(f"Could not read image '{path}': {exc}") from exc
        return self.scan_array(image)

    def scan_array(self, rgb_image: Any) -> list[DetectedFace]:
        """Detect and encode faces in an in-memory RGB array (used by video mode)."""
        face_recognition = _import_face_recognition()
        locations = face_recognition.face_locations(rgb_image, model="hog")
        if not locations:
            return []
        encodings = face_recognition.face_encodings(rgb_image, locations)
        return [
            DetectedFace(
                box=Box(int(top), int(right), int(bottom), int(left)),
                encoding=tuple(float(value) for value in encoding),
            )
            for (top, right, bottom, left), encoding in zip(locations, encodings)
        ]


class ManifestBackend(FaceBackend):
    """Offline demo backend driven by ``annotations.json`` (simulated detections)."""

    name = "demo manifest (simulated)"
    simulated = True

    def __init__(self, demo_dir: Path | None = None) -> None:
        self.demo_dir = Path(demo_dir).resolve() if demo_dir else default_demo_dir()
        manifest_path = self.demo_dir / "annotations.json"
        if not manifest_path.is_file():
            raise BackendError(
                f"Demo manifest not found: {manifest_path}. Regenerate the synthetic assets with "
                "'python scripts/generate_placeholder_assets.py'."
            )
        try:
            with manifest_path.open("r", encoding="utf-8") as handle:
                manifest = json.load(handle)
            if not isinstance(manifest, dict):
                raise TypeError("top-level JSON value must be an object")
            self._identities: list[str] = [str(name) for name in manifest.get("identities", [])]
            self._entries: dict[str, dict[str, Any]] = {}
            for group in ("known", "unknown", "groups"):
                for entry in manifest.get(group, []):
                    key = str(entry["path"]).replace("\\", "/")
                    self._entries[key] = entry
            self._video_frames: list[str] = [
                str(item).replace("\\", "/") for item in manifest.get("video_frames", [])
            ]
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise BackendError(f"Could not read demo manifest {manifest_path}: {exc}") from exc
        self._vector_size = max(1, len(self._identities) + 1)
        self._unknown_index = len(self._identities)
        self._vectors: dict[int, tuple[float, ...]] = {}

    def _vector_for(self, label: str | None) -> tuple[float, ...]:
        index = self._identities.index(label) if label in self._identities else self._unknown_index
        if index not in self._vectors:
            vector = [0.0] * self._vector_size
            vector[index] = 1.0
            self._vectors[index] = tuple(vector)
        return self._vectors[index]

    def resolve_image(self, image_path: Path) -> Path:
        path = Path(image_path)
        if not path.is_absolute() and not path.exists():
            candidate = self.demo_dir / path
            if candidate.exists():
                path = candidate
        path = path.resolve()
        if not path.is_file():
            raise BackendError(f"Image file not found: {image_path}")
        return path

    def _manifest_key(self, resolved_path: Path) -> str | None:
        try:
            return resolved_path.relative_to(self.demo_dir).as_posix()
        except ValueError:
            return None

    def _require_entry(self, image_path: Path) -> tuple[Path, dict[str, Any]]:
        resolved = self.resolve_image(image_path)
        key = self._manifest_key(resolved)
        entry = self._entries.get(key) if key else None
        if entry is None:
            raise BackendError(
                f"Demo mode uses simulated detections from annotations.json, and '{image_path}' is not part of "
                "the bundled synthetic set.\nPass one of the images under "
                f"'{self.demo_dir}' (for example 'groups/team.png') or drop --demo to analyze real images."
            )
        return resolved, entry

    def scan(self, image_path: Path) -> list[DetectedFace]:
        resolved, entry = self._require_entry(image_path)
        try:
            with Image.open(resolved) as image:
                width, height = image.size
        except OSError as exc:
            raise BackendError(f"Could not read demo image '{resolved}': {exc}") from exc
        if "faces" in entry:
            annotated = list(entry["faces"])
        else:
            annotated = [{"label": entry.get("name"), "box": entry["box"]}]
        faces: list[DetectedFace] = []
        try:
            for item in annotated:
                raw_box = item["box"]
                box = Box(
                    top=int(raw_box["top"]),
                    right=int(raw_box["right"]),
                    bottom=int(raw_box["bottom"]),
                    left=int(raw_box["left"]),
                )
                clamped = crop_box(box, width, height)
                if clamped is None:
                    raise BackendError(f"Demo manifest contains an out-of-bounds box for '{entry['path']}'.")
                faces.append(DetectedFace(box=clamped, encoding=self._vector_for(item.get("label"))))
        except (KeyError, TypeError, ValueError) as exc:
            raise BackendError(f"Demo manifest entry for '{entry.get('path', '?')}' is malformed: {exc}") from exc
        return faces

    def video_frames(self) -> list[Path]:
        """Return the synthetic frames used by ``video --demo``."""
        if not self._video_frames:
            raise BackendError("Demo manifest does not define any video frames.")
        frames: list[Path] = []
        for key in self._video_frames:
            path = self.demo_dir / key
            if not path.is_file():
                raise BackendError(f"Demo video frame not found: {path}")
            frames.append(path)
        return frames


def load_known_faces(
    backend: FaceBackend,
    known_dir: Path,
) -> tuple[dict[str, tuple[float, ...]], list[str]]:
    """Encode one reference face per image in ``known_dir``.

    Each file name becomes a display name (``alex-morgan.png`` -> ``Alex
    Morgan``). Files without exactly one usable face are reported in the
    returned warning list instead of aborting the whole run.
    """
    directory = Path(known_dir)
    if not directory.is_dir():
        raise BackendError(f"Known faces directory not found: {directory}")
    images = sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
    )
    if not images:
        raise BackendError(
            f"No image files found in known faces directory: {directory}. "
            "Add one clear, front-facing photo per person (JPG, PNG, BMP or WebP)."
        )
    known: dict[str, tuple[float, ...]] = {}
    warnings: list[str] = []
    for image_path in images:
        try:
            label = display_name_from_stem(image_path.stem)
        except ValueError as exc:
            warnings.append(f"{image_path.name}: {exc}")
            continue
        if label in known:
            warnings.append(f"{image_path.name}: duplicate name '{label}', skipped")
            continue
        try:
            faces = backend.scan(image_path)
        except (BackendError, OSError, ValueError) as exc:
            warnings.append(f"{image_path.name}: {exc}")
            continue
        if not faces:
            warnings.append(f"{image_path.name}: no face found, skipped")
            continue
        if len(faces) > 1:
            faces = sorted(faces, key=lambda face: face.box.width * face.box.height, reverse=True)
            warnings.append(f"{image_path.name}: {len(faces)} faces found, using the largest")
        known[label] = faces[0].encoding
    if not known:
        detail = "; ".join(warnings) if warnings else "no usable faces"
        raise BackendError(f"Could not build any known faces from {directory}: {detail}")
    return known, warnings
