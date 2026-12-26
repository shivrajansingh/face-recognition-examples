import unittest

from face_recognition_examples.geometry import (
    Box,
    box_to_xyxy,
    clamp_box,
    crop_box,
    ensure_valid_box,
    expand_box,
    place_label,
    scale_box,
    should_process_frame,
    sort_boxes,
)


class BoxHelperTests(unittest.TestCase):
    def test_box_dimensions_and_dict(self):
        box = Box(top=10, right=60, bottom=70, left=20)
        self.assertEqual(box.width, 40)
        self.assertEqual(box.height, 60)
        self.assertEqual(box.as_dict(), {"top": 10, "right": 60, "bottom": 70, "left": 20})

    def test_ensure_valid_box_accepts_normal_box(self):
        box = Box(0, 10, 10, 0)
        self.assertIs(ensure_valid_box(box), box)

    def test_ensure_valid_box_rejects_degenerate_boxes(self):
        with self.assertRaises(ValueError):
            ensure_valid_box(Box(10, 10, 20, 10))
        with self.assertRaises(ValueError):
            ensure_valid_box(Box(20, 30, 10, 10))

    def test_clamp_box_clips_to_image_bounds(self):
        self.assertEqual(clamp_box(Box(-5, 120, 80, -10), 100, 60), Box(0, 100, 60, 0))

    def test_clamp_box_rejects_non_positive_image_size(self):
        with self.assertRaises(ValueError):
            clamp_box(Box(0, 10, 10, 0), 0, 10)

    def test_crop_box_returns_none_when_nothing_remains(self):
        self.assertIsNone(crop_box(Box(100, 150, 160, 120), 100, 100))
        self.assertIsNone(crop_box(Box(10, 10, 10, 10), 100, 100))

    def test_crop_box_returns_clipped_box(self):
        self.assertEqual(crop_box(Box(-10, 50, 60, 20), 100, 100), Box(0, 50, 60, 20))

    def test_expand_box_grows_and_clips(self):
        self.assertEqual(expand_box(Box(20, 60, 70, 30), 10, 100, 100), Box(10, 70, 80, 20))
        self.assertEqual(expand_box(Box(2, 60, 70, 30), 10, 100, 100), Box(0, 70, 80, 20))

    def test_expand_box_rejects_negative_margin(self):
        with self.assertRaises(ValueError):
            expand_box(Box(10, 20, 30, 5), -1, 100, 100)

    def test_scale_box_rounds_and_clamps(self):
        self.assertEqual(scale_box(Box(10, 40, 80, 20), 0.25), Box(2, 10, 20, 5))
        self.assertEqual(scale_box(Box(10, 40, 80, 20), 4.0, 100, 100), Box(40, 100, 100, 80))

    def test_scale_box_rejects_non_positive_factor(self):
        with self.assertRaises(ValueError):
            scale_box(Box(10, 40, 80, 20), 0)

    def test_box_to_xyxy(self):
        self.assertEqual(box_to_xyxy(Box(10, 60, 70, 20)), (20, 10, 60, 70))


class SortingTests(unittest.TestCase):
    def test_sort_boxes_uses_reading_order(self):
        right = Box(110, 300, 200, 220)
        left = Box(100, 100, 190, 20)
        middle = Box(104, 200, 194, 120)
        next_row = Box(300, 100, 390, 20)
        self.assertEqual(sort_boxes([right, next_row, middle, left]), [left, middle, right, next_row])

    def test_sort_boxes_empty(self):
        self.assertEqual(sort_boxes([]), [])

    def test_sort_boxes_rejects_negative_tolerance(self):
        with self.assertRaises(ValueError):
            sort_boxes([Box(0, 10, 10, 0)], row_tolerance=-1)


class LabelPlacementTests(unittest.TestCase):
    def test_place_label_above_box_when_there_is_room(self):
        self.assertEqual(place_label(Box(100, 200, 180, 120), (60, 20), (300, 300), gap=4), (120, 76))

    def test_place_label_below_box_when_top_is_crowded(self):
        self.assertEqual(place_label(Box(10, 200, 90, 120), (60, 20), (300, 300), gap=4), (120, 94))

    def test_place_label_stays_inside_image(self):
        self.assertEqual(place_label(Box(10, 200, 290, 280), (60, 20), (300, 300), gap=4), (240, 280))


class FrameSchedulingTests(unittest.TestCase):
    def test_should_process_frame(self):
        self.assertEqual([should_process_frame(i, 2) for i in range(5)], [True, False, True, False, True])
        self.assertTrue(all(should_process_frame(i, 1) for i in range(3)))

    def test_should_process_frame_validates_arguments(self):
        with self.assertRaises(ValueError):
            should_process_frame(-1, 2)
        with self.assertRaises(ValueError):
            should_process_frame(0, 0)


if __name__ == "__main__":
    unittest.main()
