import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from examples.parts_demo import make_sample
from tool_registry import TOOL_REGISTRY, execute_tool
from tools import _image_io


class MeasureComponentsTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(_image_io, "OUTPUT_DIR", self.folder))
        self.measure = TOOL_REGISTRY["measure_components"]

    def save(self, image):
        return str(_image_io.save_png(image, "垫片 样图.png", "input"))

    def test_hole_noise_and_exact_area_limit(self):
        mask = np.zeros((6, 12), dtype=np.uint8)
        mask[1:4, 2:5] = 255
        mask[2, 3] = 0
        mask[5, 10] = 255
        path = self.save(mask)
        result = self.measure(path=path, min_area=8)
        self.assertEqual(result["raw_count"], 2)
        self.assertEqual(result["filtered_count"], 1)
        self.assertEqual(result["total_count"], 1)
        self.assertEqual(result["components"], [{
            "id": 1, "area_px": 8, "bbox_xywh": [2, 1, 3, 3], "centroid_xy": [3, 2],
        }])
        self.assertIsNone(result["output_path"])
        self.assertEqual(list(self.folder.iterdir()), [Path(path)])

    def test_black_foreground_diagonal_contact(self):
        path = self.save(np.array([[0, 255], [255, 0]], dtype=np.uint8))
        result = self.measure(path=path, foreground="black", min_area=2)
        self.assertEqual(result["total_count"], 1)
        self.assertEqual(result["components"][0]["centroid_xy"], [0.5, 0.5])

    def test_zero_results(self):
        for image in (np.zeros((4, 5), np.uint8), np.full((4, 5), 255, np.uint8)):
            result = self.measure(path=self.save(image))
            self.assertEqual(result["total_count"], 0)
            self.assertEqual(result["components"], [])

    def test_invalid_masks_and_parameters(self):
        for image in [np.array([[128]], np.uint8), np.zeros((2, 2), np.uint16),
                      np.zeros((2, 2, 3), np.uint8)]:
            with self.assertRaisesRegex(ValueError, "threshold_image"):
                self.measure(path=self.save(image))
        path = self.save(np.zeros((2, 3), np.uint8))
        for params in [{"min_area": 0}, {"min_area": True}, {"min_area": "10"},
                       {"foreground": "auto"}, {"save_image": 1}]:
            with self.subTest(params=params), self.assertRaises(ValueError):
                self.measure(path=path, **params)

    def test_truncation_preserves_total_and_largest_region(self):
        image = np.zeros((31, 30), np.uint8)
        image[:30:3, ::3] = 255
        image[30, :4] = 255
        result = self.measure(path=self.save(image), min_area=1)
        self.assertTrue(result["details_truncated"])
        self.assertEqual(result["total_count"], 101)
        self.assertEqual(len(result["components"]), 50)
        self.assertEqual(result["components"][0]["area_px"], 4)

    def test_threshold_then_measure_via_agent_protocol(self):
        source = self.save(make_sample())
        binary = TOOL_REGISTRY["threshold_image"](path=source)
        path = binary["output_path"]
        original = Path(path).read_bytes()
        fn = SimpleNamespace(name="measure_components",
                             arguments=json.dumps({"path": path, "save_image": True}))
        result = json.loads(execute_tool(SimpleNamespace(function=fn)))
        self.assertEqual(result["total_count"], 6)
        self.assertFalse(result["details_truncated"])
        self.assertEqual(Path(path).read_bytes(), original)
        marked = _image_io.read_image(result["output_path"])
        self.assertEqual(marked.shape, (320, 480, 3))
        self.assertTrue(np.any(marked[:, :, 0] != marked[:, :, 1]))

    def test_demo_failure_modes(self):
        for threshold, min_area, touching, expected in [
            (127, 1, False, 9), (150, 100, False, 5), (127, 100, True, 5),
        ]:
            with self.subTest(threshold=threshold, min_area=min_area, touching=touching):
                path = self.save(make_sample(touching))
                binary = TOOL_REGISTRY["threshold_image"](path=path, threshold=threshold)
                result = self.measure(path=binary["output_path"], min_area=min_area)
                self.assertEqual(result["total_count"], expected)
                largest_width = result["components"][0]["bbox_xywh"][2]
                self.assertEqual(largest_width, 201 if touching else 101)
