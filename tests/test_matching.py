import math
import unittest

from face_recognition_examples.matching import (
    DEFAULT_TOLERANCE,
    euclidean_distance,
    nearest_match,
    validate_tolerance,
)


class EuclideanDistanceTests(unittest.TestCase):
    def test_known_distance(self):
        self.assertAlmostEqual(euclidean_distance([0, 0], [3, 4]), 5.0)
        self.assertAlmostEqual(euclidean_distance((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), math.sqrt(2))

    def test_identical_encodings_have_zero_distance(self):
        self.assertEqual(euclidean_distance([0.25, 0.5], [0.25, 0.5]), 0.0)

    def test_mismatched_or_empty_encodings_are_rejected(self):
        with self.assertRaises(ValueError):
            euclidean_distance([1, 2], [1, 2, 3])
        with self.assertRaises(ValueError):
            euclidean_distance([], [])


class ToleranceTests(unittest.TestCase):
    def test_valid_tolerances(self):
        self.assertEqual(validate_tolerance(0.6), 0.6)
        self.assertEqual(validate_tolerance(1), 1.0)
        self.assertEqual(validate_tolerance(0.001), 0.001)

    def test_invalid_tolerance_values(self):
        for value in (0, 0.0, -0.1, 1.01, float("nan")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_tolerance(value)

    def test_invalid_tolerance_types(self):
        for value in (True, "0.6", None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                validate_tolerance(value)  # type: ignore[arg-type]


class NearestMatchTests(unittest.TestCase):
    def setUp(self):
        self.known = {"Alex Morgan": (1.0, 0.0, 0.0), "Jordan Lee": (0.0, 1.0, 0.0)}

    def test_picks_the_closest_known_face(self):
        result = nearest_match((0.9, 0.1, 0.0), self.known)
        self.assertTrue(result.matched)
        self.assertEqual(result.label, "Alex Morgan")
        self.assertAlmostEqual(result.distance, math.sqrt(0.02))
        self.assertEqual(result.tolerance, DEFAULT_TOLERANCE)

    def test_reports_no_match_beyond_tolerance(self):
        result = nearest_match((0.0, 0.0, 1.0), self.known, tolerance=0.6)
        self.assertFalse(result.matched)
        self.assertIsNone(result.label)
        self.assertAlmostEqual(result.distance, math.sqrt(2))

    def test_distance_equal_to_tolerance_counts_as_match(self):
        known = {"Alex Morgan": (0.0, 0.0)}
        self.assertTrue(nearest_match((0.6, 0.0), known, tolerance=0.6).matched)
        self.assertFalse(nearest_match((0.6, 0.0), known, tolerance=0.599).matched)

    def test_ties_keep_the_first_known_entry(self):
        known = {"First": (1.0, 0.0), "Second": (0.0, 1.0)}
        result = nearest_match((0.5, 0.5), known, tolerance=0.8)
        self.assertTrue(result.matched)
        self.assertEqual(result.label, "First")

    def test_requires_at_least_one_known_face(self):
        with self.assertRaises(ValueError):
            nearest_match((1.0, 0.0), {})

    def test_validates_tolerance(self):
        with self.assertRaises(ValueError):
            nearest_match((1.0, 0.0), self.known, tolerance=2.0)

    def test_rejects_encoding_with_wrong_size(self):
        with self.assertRaises(ValueError):
            nearest_match((1.0, 0.0), self.known)


if __name__ == "__main__":
    unittest.main()
