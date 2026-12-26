import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from face_recognition_examples import __version__
from face_recognition_examples.cli import main
from face_recognition_examples.demo_assets import default_demo_dir


def run_cli(*args: str) -> tuple[int, str, str]:
    stdout, stderr = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = main(list(args))
    return code, stdout.getvalue(), stderr.getvalue()


class CliHelpTests(unittest.TestCase):
    def test_help_lists_every_command(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), self.assertRaises(SystemExit) as context:
            main(["--help"])
        self.assertEqual(context.exception.code, 0)
        text = stdout.getvalue()
        for command in ("find-faces", "face-match", "identify", "pull-faces", "video", "demo"):
            self.assertIn(command, text)

    def test_version(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout), self.assertRaises(SystemExit) as context:
            main(["--version"])
        self.assertEqual(context.exception.code, 0)
        self.assertIn(__version__, stdout.getvalue())

    def test_no_arguments_prints_help(self):
        code, stdout, _ = run_cli()
        self.assertEqual(code, 0)
        self.assertIn("usage: face-recognition-examples", stdout)


class CliDemoTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.out = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_find_faces_demo_json(self):
        code, stdout, _ = run_cli("find-faces", "groups/team.png", "--demo", "--json")
        self.assertEqual(code, 0)
        payload = json.loads(stdout)
        self.assertEqual(payload["face_count"], 3)
        self.assertTrue(payload["simulated"])
        self.assertEqual(set(payload["faces"][0]["box"]), {"top", "right", "bottom", "left"})

    def test_face_match_demo_match_and_mismatch(self):
        code, stdout, _ = run_cli(
            "face-match", "known/alex-morgan.png", "unknown/alex-lookup.png", "--demo", "--json"
        )
        self.assertEqual(code, 0)
        match = json.loads(stdout)
        self.assertTrue(match["matched"])
        self.assertEqual(match["reference_label"], "Alex Morgan")
        self.assertAlmostEqual(match["distance"], 0.0)

        code, stdout, _ = run_cli("face-match", "known/alex-morgan.png", "unknown/stranger.png", "--demo", "--json")
        self.assertEqual(code, 0)
        mismatch = json.loads(stdout)
        self.assertFalse(mismatch["matched"])
        self.assertGreater(mismatch["distance"], mismatch["tolerance"])

    def test_identify_demo_writes_annotated_image(self):
        output = self.out / "identify.png"
        code, stdout, _ = run_cli("identify", "groups/team.png", "--demo", "--output", str(output), "--json")
        self.assertEqual(code, 0)
        payload = json.loads(stdout)
        self.assertEqual([face["label"] for face in payload["faces"]], ["Alex Morgan", "Jordan Lee", "Unknown"])
        self.assertEqual([face["matched"] for face in payload["faces"]], [True, True, False])
        self.assertTrue(output.is_file())
        with Image.open(output) as image:
            self.assertEqual(image.size, (720, 420))

    def test_pull_faces_demo_writes_crops(self):
        folder = self.out / "faces"
        code, stdout, _ = run_cli(
            "pull-faces", "groups/team.png", "--demo", "--output-dir", str(folder), "--format", "png", "--json"
        )
        self.assertEqual(code, 0)
        payload = json.loads(stdout)
        self.assertEqual(payload["crop_count"], 3)
        self.assertEqual(sorted(path.name for path in folder.iterdir()), ["face-01.png", "face-02.png", "face-03.png"])

    def test_video_demo_writes_frames(self):
        folder = self.out / "video"
        code, stdout, _ = run_cli("video", "--demo", "--output-dir", str(folder))
        self.assertEqual(code, 0)
        self.assertEqual(sorted(path.name for path in folder.iterdir()), ["frame-01.png", "frame-02.png"])
        self.assertIn("Alex Morgan", stdout)
        self.assertIn("Unknown", stdout)

    def test_demo_command_runs_every_example(self):
        folder = self.out / "demo"
        code, stdout, _ = run_cli("demo", "--output-dir", str(folder))
        self.assertEqual(code, 0)
        self.assertTrue((folder / "identify.png").is_file())
        self.assertEqual(len(list((folder / "faces").glob("face-*.png"))), 3)
        self.assertEqual(len(list((folder / "video").glob("frame-*.png"))), 2)
        self.assertIn("MATCH", stdout)
        self.assertIn("NO MATCH", stdout)

    def test_demo_mode_rejects_images_outside_the_manifest(self):
        outside = self.out / "outside.png"
        Image.new("RGB", (32, 32), (0, 0, 0)).save(outside)
        code, _, stderr = run_cli("find-faces", str(outside), "--demo")
        self.assertEqual(code, 2)
        self.assertIn("not part of the bundled synthetic set", stderr)

    def test_missing_image_returns_error_code(self):
        code, _, stderr = run_cli("find-faces", "groups/missing.png", "--demo")
        self.assertEqual(code, 2)
        self.assertIn("Image file not found", stderr)

    def test_invalid_tolerance_returns_error_code(self):
        code, _, stderr = run_cli(
            "face-match", "known/alex-morgan.png", "unknown/stranger.png", "--demo", "--tolerance", "1.5"
        )
        self.assertEqual(code, 2)
        self.assertIn("Tolerance", stderr)

    def test_identify_requires_known_dir_without_demo(self):
        code, _, stderr = run_cli("identify", str(default_demo_dir() / "groups" / "team.png"))
        self.assertEqual(code, 2)
        self.assertIn("--known-dir", stderr)

    @unittest.skipIf(
        importlib.util.find_spec("face_recognition") is not None,
        "face_recognition is installed, so the missing-dependency path does not apply",
    )
    def test_real_mode_explains_missing_optional_dependency(self):
        image = default_demo_dir() / "groups" / "team.png"
        code, _, stderr = run_cli("find-faces", str(image))
        self.assertEqual(code, 2)
        self.assertIn("requirements-cv.txt", stderr)
        self.assertIn("face_recognition", stderr)


if __name__ == "__main__":
    unittest.main()
