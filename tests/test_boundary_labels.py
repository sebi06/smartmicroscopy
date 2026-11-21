"""Regression tests for narrow-gap boundary targets."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from examples.deep_learning.boundary_labels import (
    add_close_nucleus_boundaries,
    generate_boundary_labels,
)


class BoundaryLabelTests(unittest.TestCase):
    def test_only_one_and_two_pixel_gaps_are_marked(self):
        for gap in (1, 2, 3):
            mask = np.zeros((9, 12), dtype=np.uint8)
            mask[1:8, 1:4] = 128
            mask[1:8, 4 + gap : 7 + gap] = 128
            for oriented in (mask, mask.T):
                with self.subTest(gap=gap, transposed=oriented is not mask):
                    labels = add_close_nucleus_boundaries(oriented)
                    np.testing.assert_array_equal(labels == 1, oriented > 0)
                    row = labels if oriented is mask else labels.T
                    np.testing.assert_array_equal(row[4, 4 : 4 + gap], 2 if gap <= 2 else 0)
                    if gap == 3:
                        self.assertFalse(np.any(labels == 2))
                    self.assertEqual(row[4, 0], 0)

    def test_gap_inside_one_nucleus_is_not_a_boundary(self):
        mask = np.zeros((9, 9), dtype=np.uint8)
        mask[1:8, 1:3] = 1
        mask[1:8, 5:7] = 1
        mask[1, 1:7] = 1
        np.testing.assert_array_equal(add_close_nucleus_boundaries(mask), mask)
        np.testing.assert_array_equal(add_close_nucleus_boundaries(np.zeros_like(mask)), 0)

    def test_diagonal_distances_and_touching_components(self):
        mask = np.zeros((5, 5), dtype=np.uint8)
        mask[1, 1] = mask[3, 3] = 255
        self.assertEqual(add_close_nucleus_boundaries(mask, 2)[2, 2], 2)
        self.assertEqual(add_close_nucleus_boundaries(mask, 1)[2, 2], 0)
        mask[2, 2] = 255
        self.assertFalse(np.any(add_close_nucleus_boundaries(mask) == 2))

    def test_image_edges_do_not_wrap(self):
        mask = np.zeros((7, 10), dtype=np.uint8)
        mask[:, 0] = mask[:, -1] = 128
        self.assertFalse(np.any(add_close_nucleus_boundaries(mask) == 2))

    def test_invalid_inputs_are_rejected(self):
        for mask in (
            np.zeros((3, 3, 3), dtype=np.uint8),
            np.zeros((0, 3), dtype=np.uint8),
            np.array([[0, 1, 2]], dtype=np.uint8),
            np.array([[0, -1]], dtype=np.int16),
            np.zeros((3, 3), dtype=float),
        ):
            with self.subTest(shape=mask.shape, dtype=mask.dtype):
                with self.assertRaises(ValueError):
                    add_close_nucleus_boundaries(mask)
        for gap in (0, -1, 1.5, True):
            with self.subTest(gap=gap):
                with self.assertRaises(ValueError):
                    add_close_nucleus_boundaries(np.zeros((3, 3), dtype=np.uint8), gap)

    def test_generation_preserves_sources_and_refuses_overwrites(self):
        with tempfile.TemporaryDirectory() as directory:
            source_dir = Path(directory) / "labels"
            output_dir = Path(directory) / "labels_with_boundaries"
            source_dir.mkdir()
            mask = np.zeros((7, 9), dtype=np.uint8)
            mask[1:6, 1:3] = mask[1:6, 5:7] = 128
            source = source_dir / "sample.png"
            Image.fromarray(mask).save(source)
            original_bytes = source.read_bytes()
            outputs = generate_boundary_labels(source_dir, output_dir)
            with Image.open(outputs[0]) as image:
                labels = np.array(image)
            np.testing.assert_array_equal(labels == 128, mask > 0)
            self.assertEqual(set(np.unique(labels)), {0, 128, 255})
            expected_ids = add_close_nucleus_boundaries(mask)
            for stored_value, class_id in ((0, 0), (128, 1), (255, 2)):
                np.testing.assert_array_equal(labels == stored_value, expected_ids == class_id)
            self.assertEqual(source.read_bytes(), original_bytes)
            with self.assertRaises(FileExistsError):
                generate_boundary_labels(source_dir, output_dir)
            with self.assertRaises(ValueError):
                generate_boundary_labels(source_dir, source_dir)


if __name__ == "__main__":
    unittest.main()
