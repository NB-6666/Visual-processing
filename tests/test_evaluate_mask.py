import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from tool_registry import TOOL_REGISTRY
from tools import _image_io


class EvaluateMaskTests(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(_image_io, "OUTPUT_DIR", folder))
        self.evaluate = TOOL_REGISTRY["evaluate_mask"]

    def save(self, pixels):
        image = np.array(pixels, dtype=np.uint8) * 255
        return str(_image_io.save_png(image, "分割.png", "mask"))

    def test_known_counts_and_metrics(self):
        predicted = self.save([[1, 1, 1], [0, 0, 0]])
        actual = self.save([[1, 0, 0], [1, 0, 0]])
        result = self.evaluate(path=predicted, reference_path=actual)
        self.assertEqual(result, {
            "tp": 1, "fp": 2, "fn": 1, "tn": 2,
            "precision": 1/3, "recall": 1/2, "iou": 1/4, "f1": 2/5,
        })
        black = self.evaluate(path=predicted, reference_path=actual, foreground="black")
        self.assertEqual(black["iou"], 2/5)

    def test_empty_predictions(self):
        empty = self.save([[0, 0]])
        result = self.evaluate(path=empty, reference_path=self.save([[1, 0]]))
        self.assertIsNone(result["precision"])
        self.assertEqual(result["recall"], 0)
        self.assertEqual(result["iou"], 0)
        result = self.evaluate(path=empty, reference_path=self.save([[0, 0]]))
        for key in ("precision", "recall", "iou", "f1"):
            self.assertIsNone(result[key])
        json.dumps(result, allow_nan=False)

    def test_reject_mismatched_shapes(self):
        with self.assertRaisesRegex(ValueError, "宽高"):
            self.evaluate(path=self.save([[1, 0]]), reference_path=self.save([[1], [0]]))
