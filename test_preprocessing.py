import cv2
import numpy as np
import unittest

from preprocessing import PreprocessConfig, preprocess


class PreprocessingTests(unittest.TestCase):
    def test_preprocess_resizes_and_preserves_box_mapping(self) -> None:
        image = np.zeros((1200, 1600, 3), dtype=np.uint8)
        result = preprocess(image, PreprocessConfig(max_side=800, weather="clear"))

        self.assertEqual(result.bgr.shape, (600, 800, 3))
        self.assertEqual(result.hsv.shape, result.bgr.shape)
        self.assertEqual(result.restore_box((50, 75, 100, 120)), (100, 150, 200, 240))

    def test_preprocess_exposes_detection_color_spaces(self) -> None:
        image = np.full((100, 140, 3), (30, 30, 200), dtype=np.uint8)
        result = preprocess(image, PreprocessConfig(weather="clear"))

        self.assertEqual(cv2.cvtColor(result.bgr, cv2.COLOR_BGR2HSV).shape, result.hsv.shape)
        self.assertEqual(result.hsv.dtype, np.uint8)
        self.assertEqual(result.lab.dtype, np.uint8)
        self.assertEqual(result.ycrcb.dtype, np.uint8)

    def test_invalid_input_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "three-channel"):
            preprocess(np.zeros((10, 10), dtype=np.uint8))


if __name__ == "__main__":
    unittest.main()
