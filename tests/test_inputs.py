import unittest

from face_recognition_examples.inputs import (
    display_name_from_stem,
    parse_video_source,
    validate_output_prefix,
)


class VideoSourceTests(unittest.TestCase):
    def test_camera_indices(self):
        self.assertEqual(parse_video_source("0"), 0)
        self.assertEqual(parse_video_source(" 2 "), 2)
        self.assertEqual(parse_video_source("01"), 1)

    def test_file_paths_are_kept_as_text(self):
        self.assertEqual(parse_video_source("clip.mp4"), "clip.mp4")
        self.assertEqual(parse_video_source(" C:\\videos\\clip.mp4 "), "C:\\videos\\clip.mp4")

    def test_invalid_sources(self):
        for value in ("", "   ", "-1", "-0"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                parse_video_source(value)


class DisplayNameTests(unittest.TestCase):
    def test_separators_become_spaces(self):
        self.assertEqual(display_name_from_stem("alex-morgan"), "Alex Morgan")
        self.assertEqual(display_name_from_stem("sam_rivera"), "Sam Rivera")
        self.assertEqual(display_name_from_stem("jordan-lee-2"), "Jordan Lee 2")

    def test_existing_capitalisation_is_preserved(self):
        self.assertEqual(display_name_from_stem("Alex Morgan"), "Alex Morgan")

    def test_empty_stem_is_rejected(self):
        for value in ("", "   ", "---", "___"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                display_name_from_stem(value)


class OutputPrefixTests(unittest.TestCase):
    def test_valid_prefixes(self):
        self.assertEqual(validate_output_prefix("face"), "face")
        self.assertEqual(validate_output_prefix(" face_01 "), "face_01")
        self.assertEqual(validate_output_prefix("crop-2026.01"), "crop-2026.01")

    def test_invalid_prefixes(self):
        for value in ("", "   ", "../evil", "a/b", "a\\b", "..", ".hidden", "face name", "face:1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_output_prefix(value)


if __name__ == "__main__":
    unittest.main()
