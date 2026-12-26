import json
import math
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from face_recognition_examples.backend import (
    BackendError,
    ManifestBackend,
    load_known_faces,
)


def make_demo(root: Path) -> Path:
    demo = root / "demo"
    (demo / "known").mkdir(parents=True)
    (demo / "unknown").mkdir()
    (demo / "groups").mkdir()
    for relative in ("known/alex.png", "unknown/other.png", "groups/duo.png"):
        Image.new("RGB", (100, 100), (240, 240, 240)).save(demo / relative)
    manifest = {
        "identities": ["Alex Morgan", "Jordan Lee"],
        "known": [
            {
                "id": "alex",
                "name": "Alex Morgan",
                "path": "known/alex.png",
                "box": {"top": 10, "right": 60, "bottom": 70, "left": 10},
            }
        ],
        "unknown": [
            {
                "id": "other",
                "name": None,
                "path": "unknown/other.png",
                "box": {"top": 10, "right": 60, "bottom": 70, "left": 10},
            }
        ],
        "groups": [
            {
                "id": "duo",
                "path": "groups/duo.png",
                "faces": [
                    {"label": "Alex Morgan", "box": {"top": 10, "right": 40, "bottom": 50, "left": 5}},
                    {"label": None, "box": {"top": 10, "right": 95, "bottom": 50, "left": 60}},
                ],
            }
        ],
        "video_frames": ["groups/duo.png"],
    }
    (demo / "annotations.json").write_text(json.dumps(manifest), encoding="utf-8")
    return demo


class ManifestBackendTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.demo = make_demo(self.root)
        self.backend = ManifestBackend(self.demo)

    def tearDown(self):
        self._tmp.cleanup()

    def test_scan_known_portrait_returns_identity_vector(self):
        faces = self.backend.scan(self.demo / "known" / "alex.png")
        self.assertEqual(len(faces), 1)
        self.assertEqual(faces[0].encoding, (1.0, 0.0, 0.0))
        self.assertEqual(faces[0].box.as_dict(), {"top": 10, "right": 60, "bottom": 70, "left": 10})
        self.assertIsNone(faces[0].label)

    def test_scan_unknown_portrait_uses_unknown_slot(self):
        faces = self.backend.scan(self.demo / "unknown" / "other.png")
        self.assertEqual(faces[0].encoding, (0.0, 0.0, 1.0))

    def test_relative_paths_resolve_inside_demo_folder(self):
        faces = self.backend.scan(Path("groups/duo.png"))
        self.assertEqual(len(faces), 2)
        self.assertEqual(self.backend.resolve_image(Path("groups/duo.png")), (self.demo / "groups" / "duo.png").resolve())

    def test_identify_matches_known_and_rejects_unknown(self):
        known = {"Alex Morgan": (1.0, 0.0, 0.0)}
        faces = self.backend.identify(Path("groups/duo.png"), known)
        self.assertEqual([face.label for face in faces], ["Alex Morgan", None])
        self.assertAlmostEqual(faces[0].distance, 0.0)
        self.assertAlmostEqual(faces[1].distance, math.sqrt(2))
        self.assertTrue(faces[0].matched)
        self.assertFalse(faces[1].matched)

    def test_images_outside_the_manifest_are_rejected(self):
        outside = self.root / "outside.png"
        Image.new("RGB", (32, 32), (0, 0, 0)).save(outside)
        with self.assertRaises(BackendError) as context:
            self.backend.scan(outside)
        self.assertIn("annotations.json", str(context.exception))

    def test_missing_image_is_reported(self):
        with self.assertRaises(BackendError):
            self.backend.scan(Path("groups/missing.png"))

    def test_video_frames(self):
        self.assertEqual(self.backend.video_frames(), [(self.demo / "groups" / "duo.png").resolve()])

    def test_missing_manifest_is_reported(self):
        with self.assertRaises(BackendError):
            ManifestBackend(self.root / "does-not-exist")

    def test_out_of_bounds_annotation_is_reported(self):
        manifest_path = self.demo / "annotations.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["known"][0]["box"] = {"top": 200, "right": 260, "bottom": 260, "left": 200}
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaises(BackendError):
            ManifestBackend(self.demo).scan(self.demo / "known" / "alex.png")


class LoadKnownFacesTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.demo = make_demo(self.root)
        self.backend = ManifestBackend(self.demo)

    def tearDown(self):
        self._tmp.cleanup()

    def test_builds_names_from_file_names(self):
        known, warnings = load_known_faces(self.backend, self.demo / "known")
        self.assertEqual(known, {"Alex": (1.0, 0.0, 0.0)})
        self.assertEqual(warnings, [])

    def test_empty_folder_is_reported(self):
        empty = self.root / "empty"
        empty.mkdir()
        with self.assertRaises(BackendError):
            load_known_faces(self.backend, empty)

    def test_missing_folder_is_reported(self):
        with self.assertRaises(BackendError):
            load_known_faces(self.backend, self.root / "missing")

    def test_unusable_images_produce_warnings_and_an_error(self):
        folder = self.root / "unlisted"
        folder.mkdir()
        Image.new("RGB", (32, 32), (0, 0, 0)).save(folder / "alex.png")
        with self.assertRaises(BackendError) as context:
            load_known_faces(self.backend, folder)
        self.assertIn("alex.png", str(context.exception))


if __name__ == "__main__":
    unittest.main()
