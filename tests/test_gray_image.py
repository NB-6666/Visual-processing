import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from tool_registry import TOOL_REGISTRY, TOOL_SCHEMAS
from tools import _image_io


class GrayImageTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(TemporaryDirectory(dir=Path(__file__).parent))
        self.folder = Path(folder)
        self.enterContext(patch.object(_image_io, "OUTPUT_DIR", self.folder / "测试输出"))

    def test_png_round_trip(self):
        # 输入已经是灰度图时，16 位像素值应原样保留。
        image = np.array([[0, 300, 65535]], dtype=np.uint16)
        first = _image_io.save_png(image, "样本.png", "gray")
        second = _image_io.save_png(image, "样本.png", "gray")
        self.assertNotEqual(first, second)
        restored = _image_io.read_image(str(first))
        self.assertEqual(restored.dtype, image.dtype)
        np.testing.assert_array_equal(restored, image)

    def test_auto_registration(self):
        self.assertIn("gray_image", TOOL_REGISTRY)
        schemas = {item["function"]["name"]: item["function"] for item in TOOL_SCHEMAS}
        self.assertEqual(schemas["gray_image"]["parameters"]["required"], ["path"])

    def test_existing_gray_and_transparent_image(self):
        for pixels, expected in [
            (np.array([[0, 300, 65535]], dtype=np.uint16), [[0, 300, 65535]]),
            (np.array([[[0, 0, 255, 0], [255, 0, 0, 255]]], dtype=np.uint8), [[76, 29]]),
        ]:
            with self.subTest(shape=pixels.shape):
                source = _image_io.save_png(pixels, "测试.png", "input")
                result = TOOL_REGISTRY["gray_image"](path=str(source))
                output = _image_io.read_image(result["output_path"])
                self.assertEqual(output.dtype, pixels.dtype)
                np.testing.assert_array_equal(output, expected)

    def test_invalid_path_creates_no_output(self):
        with self.assertRaises(ValueError):
            TOOL_REGISTRY["gray_image"](path=str(self.folder / "missing.jpg"))
        self.assertFalse(_image_io.OUTPUT_DIR.exists())

    def test_gray_then_get_info(self):
        # BGR 顺序下的纯红、纯蓝两个像素，能验证颜色顺序是否正确。
        pixels = np.array([[[0, 0, 255], [255, 0, 0]]], dtype=np.uint8)
        ok, encoded = cv2.imencode(".png", pixels)
        self.assertTrue(ok)
        source = self.folder / "红 蓝.png"
        source.write_bytes(encoded.tobytes())

        result = TOOL_REGISTRY["gray_image"](path=str(source))
        path = result["output_path"]
        self.assertEqual(source.read_bytes(), encoded.tobytes())
        self.assertEqual(Path(path).parent, _image_io.OUTPUT_DIR)
        np.testing.assert_array_equal(_image_io.read_image(path), [[76, 29]])
        info = TOOL_REGISTRY["get_image_info"](path=path)
        self.assertEqual(info, {"width": 2, "height": 1, "channels": 1, "dtype": "uint8"})
