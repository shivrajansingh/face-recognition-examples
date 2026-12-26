import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from face_recognition_examples.backend import (
    BackendError,
    FaceRecognitionBackend,
    MissingDependencyError,
)


class FakeFaceRecognition(types.ModuleType):
    """Minimal stand-in for the face_recognition module to test the adapter glue."""

    def __init__(self, locations, encodings):
        super().__init__("face_recognition")
        self.locations = locations
        self.encodings = encodings
        self.calls = []

    def load_image_file(self, filename):
        self.calls.append(("load", filename))
        return f"image:{filename}"

    def face_locations(self, image, model="hog"):
        self.calls.append(("locate", image, model))
        return list(self.locations)

    def face_encodings(self, image, locations):
        self.calls.append(("encode", image, tuple(locations)))
        return [list(encoding) for encoding in self.encodings]


class RealBackendAdapterTests(unittest.TestCase):
    def _write_image(self, folder: str) -> Path:
        path = Path(folder) / "face.png"
        Image.new("RGB", (100, 100), (255, 255, 255)).save(path)
        return path

    def test_scan_calls_face_recognition_with_hog_model(self):
        fake = FakeFaceRecognition([(10, 60, 70, 20)], [[0.5, 0.25]])
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_image(tmp)
            with mock.patch.dict(sys.modules, {"face_recognition": fake}):
                faces = FaceRecognitionBackend().scan(path)
        self.assertEqual(len(faces), 1)
        self.assertEqual(faces[0].box.as_dict(), {"top": 10, "right": 60, "bottom": 70, "left": 20})
        self.assertEqual(faces[0].encoding, (0.5, 0.25))
        self.assertEqual(fake.calls[0], ("load", str(path.resolve())))
        self.assertEqual(fake.calls[1], ("locate", f"image:{path.resolve()}", "hog"))
        self.assertEqual(fake.calls[2][0], "encode")

    def test_scan_array_returns_empty_list_without_faces(self):
        fake = FakeFaceRecognition([], [])
        with mock.patch.dict(sys.modules, {"face_recognition": fake}):
            faces = FaceRecognitionBackend().scan_array(object())
        self.assertEqual(faces, [])
        self.assertEqual([call[0] for call in fake.calls], ["locate"])

    def test_identify_matches_using_encodings(self):
        fake = FakeFaceRecognition([(10, 60, 70, 20)], [[0.0, 1.0]])
        with tempfile.TemporaryDirectory() as tmp:
            path = self._write_image(tmp)
            with mock.patch.dict(sys.modules, {"face_recognition": fake}):
                faces = FaceRecognitionBackend().identify(
                    path, {"Alex Morgan": (1.0, 0.0), "Jordan Lee": (0.0, 1.0)}
                )
        self.assertEqual(faces[0].label, "Jordan Lee")
        self.assertTrue(faces[0].matched)
        self.assertAlmostEqual(faces[0].distance, 0.0)

    def test_missing_dependency_message_points_to_requirements(self):
        with (
            mock.patch.dict(sys.modules, {"face_recognition": None}),
            self.assertRaises(MissingDependencyError) as context,
        ):
            FaceRecognitionBackend().scan(Path("whatever.png"))
        self.assertIn("requirements-cv.txt", str(context.exception))

    def test_missing_image_is_reported(self):
        with self.assertRaises(BackendError):
            FaceRecognitionBackend().scan(Path("does-not-exist.png"))


if __name__ == "__main__":
    unittest.main()
