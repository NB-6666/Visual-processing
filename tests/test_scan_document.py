"""本地合成测试，不依赖用户照片、模型或网络。"""

import json
import unittest
from itertools import permutations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

import database
from agent import VisionAgent
from tool_registry import TOOL_SCHEMAS
from tools import _image_io
from tools.scan_document import locate_document, order_corners


class DocumentTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(_image_io, "OUTPUT_DIR", self.folder))
        self.enterContext(patch.object(database, "DB_PATH", self.folder / "test.db"))
        self.agent = VisionAgent()
        # 斜放一张纸，左上方有红色印记，右下方有黑色方块。
        self.image = np.zeros((480, 640, 3), np.uint8)
        self.corners = np.array([[80, 80], [540, 40], [580, 395], [50, 440]], np.int32)
        cv2.fillConvexPoly(self.image, self.corners, (230, 230, 230))
        cv2.circle(self.image, (150, 140), 20, (0, 0, 255), -1)
        cv2.rectangle(self.image, (400, 310), (460, 360), (10, 10, 10), -1)

    def scan(self, image, **options):
        path = _image_io.save_png(image, "中文 文档.png", "input")
        result = self.agent.run_tool("scan_document", path=str(path), **options)
        json.dumps(result, allow_nan=False)
        output = _image_io.read_image(result["output_path"])
        self.assertEqual(output.shape[:2], (result["output_height"], result["output_width"]))
        np.testing.assert_array_equal(_image_io.read_image(str(path)), image)
        return result, output

    def test_corner_order(self):
        for perm in permutations(self.corners):
            np.testing.assert_array_equal(order_corners(perm), self.corners)
        with self.assertRaises(ValueError):
            order_corners(np.zeros((4, 2)))

    def test_color_orientation_and_scale(self):
        result, output = self.scan(self.image, mode="color", max_size=320)
        np.testing.assert_allclose(result["corners"], self.corners, atol=5)
        self.assertGreater(result["output_width"], 500)
        red = (output[:, :, 2] > 240) & (output[:, :, 0] < 30)
        y, x = np.where(red)
        self.assertGreater(len(y), 500)
        self.assertLess(x.mean(), output.shape[1] / 3)
        self.assertLess(y.mean(), output.shape[0] / 3)

    def test_schema_and_modes(self):
        schema = next(s["function"] for s in TOOL_SCHEMAS
                      if s["function"]["name"] == "scan_document")
        self.assertEqual(schema["parameters"]["required"], ["path"])
        gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        result, binary = self.scan(gray)
        self.assertEqual(result["mode"], "binary")
        self.assertEqual(binary.ndim, 2)
        np.testing.assert_array_equal(np.unique(binary), [0, 255])
        _, trimmed = self.scan(cv2.cvtColor(self.image, cv2.COLOR_BGR2BGRA),
                               mode="gray", trim_percent=2)
        self.assertEqual(trimmed.shape, tuple(n - 2 * round(n * .02) for n in binary.shape))
        self.assertGreater(len(np.unique(trimmed)), 2)

    def test_repair_gap(self):
        edges = np.zeros((100, 120), np.uint8)
        cv2.rectangle(edges, (20, 20), (90, 75), 255, 1)
        edges[20, 50:52] = 0
        _, points = locate_document(edges)
        self.assertEqual(len(points), 4)
        self.assertEqual(edges[20, 50], 0)

    def test_failure_does_not_write_scan(self):
        with self.assertRaisesRegex(ValueError, "纸张"):
            self.scan(np.zeros_like(self.image))
        with self.assertRaisesRegex(ValueError, "8 位"):
            self.scan(self.image.astype(np.uint16))
        for options in ({"mode": "pdf"}, {"trim_percent": -1}, {"max_size": 0}):
            with self.assertRaises(ValueError):
                self.scan(self.image, **options)
        self.assertFalse(list(self.folder.glob("*_scan_*.png")))
