"""Test the tutorial's dataset code without running training/export cells."""

import ast
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
import torchvision


NOTEBOOK = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "deep_learning"
    / "SingleClassSemanticSegmentation_PyTorch.ipynb"
)


class SegmentationDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            tree = ast.parse(source)
            if any(isinstance(node, ast.ClassDef) and node.name == "SampleDataset" for node in tree.body):
                namespace = {"np": np, "torch": torch, "Path": Path, "CROP_SIZE": 8, "NUM_CLASSES": 3}
                exec(compile(tree, str(NOTEBOOK), "exec"), namespace)
                cls.dataset_type = namespace["SampleDataset"]
                break
        else:
            raise AssertionError("SampleDataset definition not found in the notebook")

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.images = self.root / "images"
        self.masks = self.root / "labels"
        self.images.mkdir()
        self.masks.mkdir()
        self.image = ((np.arange(144).reshape(12, 12) + 1) * 400).astype(np.uint16)
        self.mask = np.zeros((12, 12), dtype=np.uint8)
        self.mask[2:9, 3:5] = self.mask[2:9, 6:8] = 1
        self.mask[2:9, 5] = 2
        self.mask[9, 8] = 1
        self.save_pair()

    def save_pair(self):
        Image.fromarray(self.image).save(self.images / "sample.png")
        stored_mask = np.array([0, 128, 255], dtype=np.uint8)[self.mask]
        Image.fromarray(stored_mask).save(self.masks / "sample.png")

    def test_every_flip_and_quarter_turn_keeps_image_mask_alignment(self):
        dataset = self.dataset_type(str(self.images), str(self.masks), augment=True)
        for horizontal in (False, True):
            for vertical in (False, True):
                for turns in range(4):
                    with self.subTest(horizontal=horizontal, vertical=vertical, turns=turns):
                        with (
                            patch.object(
                                torchvision.transforms.RandomCrop, "get_params", return_value=(1, 2, 8, 8)
                            ),
                            patch.object(
                                torch, "rand",
                                side_effect=[
                                    torch.tensor(0.1 if horizontal else 0.9),
                                    torch.tensor(0.1 if vertical else 0.9),
                                ],
                            ),
                            patch.object(torch, "randint", return_value=torch.tensor(turns)),
                        ):
                            image, target = dataset[0]
                        expected_image = self.image[1:9, 2:10].astype(np.float32) / 65535.0
                        expected_mask = self.mask[1:9, 2:10]
                        if horizontal:
                            expected_image, expected_mask = np.fliplr(expected_image), np.fliplr(expected_mask)
                        if vertical:
                            expected_image, expected_mask = np.flipud(expected_image), np.flipud(expected_mask)
                        expected_image = np.rot90(expected_image, turns)
                        expected_mask = np.rot90(expected_mask, turns)
                        np.testing.assert_array_equal(image[0].numpy(), expected_image)
                        np.testing.assert_array_equal(target.argmax(dim=0).numpy(), expected_mask)
                        for class_id in range(3):
                            np.testing.assert_array_equal(target[class_id].numpy(), expected_mask == class_id)
                        self.assertEqual(image.dtype, torch.float32)
                        self.assertEqual(target.dtype, torch.float32)

    def test_preview_uses_repeatable_center_crop_without_randomness(self):
        dataset = self.dataset_type(str(self.images), str(self.masks), augment=False)
        with (
            patch.object(torchvision.transforms.RandomCrop, "get_params") as crop,
            patch.object(torch, "rand") as flip,
            patch.object(torch, "randint") as rotate,
        ):
            first = dataset[0]
            second = dataset[0]
            crop.assert_not_called()
            flip.assert_not_called()
            rotate.assert_not_called()
        for left, right in zip(first, second):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        np.testing.assert_array_equal(first[0][0].numpy(), self.image[2:10, 2:10].astype(np.float32) / 65535.0)
        np.testing.assert_array_equal(first[1].argmax(dim=0).numpy(), self.mask[2:10, 2:10])

    def test_background_only_crops_produce_valid_one_hot_targets(self):
        self.mask.fill(0)
        self.save_pair()
        for augment in (False, True):
            with self.subTest(augment=augment):
                dataset = self.dataset_type(str(self.images), str(self.masks), augment=augment)
                _, target = dataset[0]
                self.assertTrue(torch.isfinite(target).all())
                self.assertTrue((target[0] == 1).all())
                self.assertTrue((target[1] == 0).all())
                self.assertTrue((target[2] == 0).all())

    def test_class_ids_are_not_rescaled_when_a_crop_lacks_other_classes(self):
        for class_id in (1, 2):
            with self.subTest(class_id=class_id):
                self.mask.fill(class_id)
                self.save_pair()
                dataset = self.dataset_type(str(self.images), str(self.masks))
                _, target = dataset[0]
                self.assertEqual(target.shape, (3, 8, 8))
                self.assertTrue((target.argmax(dim=0) == class_id).all())
                self.assertTrue((target.sum(dim=0) == 1).all())

    def test_unmapped_grayscale_values_and_old_ids_are_rejected(self):
        for invalid_value in (1, 2, 127, 254):
            with self.subTest(invalid_value=invalid_value):
                stored_mask = np.full(self.mask.shape, invalid_value, dtype=np.uint8)
                Image.fromarray(stored_mask).save(self.masks / "sample.png")
                dataset = self.dataset_type(str(self.images), str(self.masks))
                with self.assertRaisesRegex(ValueError, "Expected stored mask values"):
                    dataset[0]

    def test_missing_pair_or_incompatible_shape_is_reported(self):
        (self.masks / "sample.png").rename(self.masks / "different.png")
        with self.assertRaisesRegex(FileNotFoundError, "Missing paired mask"):
            self.dataset_type(str(self.images), str(self.masks))
        Image.fromarray(self.mask[:10]).save(self.masks / "sample.png")
        dataset = self.dataset_type(str(self.images), str(self.masks))
        with self.assertRaisesRegex(ValueError, "matching 2D"):
            dataset[0]


class SegmentationBoundaryLearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        namespace = {"torch": torch, "nn": torch.nn, "CHANNELS": 1, "NUM_CLASSES": 3, "device": "cpu"}
        for cell in notebook["cells"]:
            if cell["cell_type"] != "code":
                continue
            tree = ast.parse("".join(cell["source"]))
            for node in tree.body:
                if isinstance(node, ast.ClassDef) and node.name == "SampleModel":
                    exec(compile(ast.Module(body=[node], type_ignores=[]), str(NOTEBOOK), "exec"), namespace)
                if isinstance(node, ast.Assign) and any(
                    isinstance(target, ast.Name) and target.id in ("class_weights", "loss_fn")
                    for target in node.targets
                ):
                    exec(compile(ast.Module(body=[node], type_ignores=[]), str(NOTEBOOK), "exec"), namespace)
        cls.model_type = namespace["SampleModel"]
        cls.loss_fn = namespace["loss_fn"]

    def test_equal_boundary_error_has_stronger_training_signal(self):
        logits = torch.zeros((1, 3, 1, 2), requires_grad=True)
        target_ids = torch.tensor([[[0, 2]]])
        targets = torch.nn.functional.one_hot(target_ids, num_classes=3).permute(0, 3, 1, 2).float()
        self.loss_fn(logits, targets).backward()
        background_gradient = logits.grad[0, :, 0, 0].abs().sum()
        boundary_gradient = logits.grad[0, :, 0, 1].abs().sum()
        self.assertGreater(boundary_gradient.item(), 10 * background_gradient.item())
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_model_uses_wider_context_without_shrinking_output(self):
        model = self.model_type()
        # Positive weights keep ReLUs active so spatial influence is measurable.
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(0.01)
        image = torch.ones((1, 1, 31, 29), requires_grad=True)
        logits = model(image)
        self.assertEqual(logits.shape, (1, 3, 31, 29))
        logits[0, 2, 15, 14].backward()
        self.assertGreater(image.grad[0, 0, 15, 21].item(), 0)
        for class_id in (0, 2):
            targets = torch.zeros_like(logits)
            targets[:, class_id] = 1
            self.assertTrue(torch.isfinite(self.loss_fn(logits, targets)))


if __name__ == "__main__":
    unittest.main()
