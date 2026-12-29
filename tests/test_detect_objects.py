import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

# 直接运行 tests 下的文件时，让 Python 也能找到项目根目录中的模块。
if __name__ == "__main__" and not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import _image_io
from tool_registry import TOOL_REGISTRY
from test_model_cache import DEFAULT_PATH


class DetectObjectsTests(unittest.TestCase):
    def setUp(self):
        # 每个测试使用独立的临时目录，结束时自动清理并恢复输出路径。
        folder = self.enterContext(TemporaryDirectory())
        self.folder = Path(folder)
        self.enterContext(patch.object(_image_io, "OUTPUT_DIR", self.folder))
        self.path = DEFAULT_PATH

    def test_tool_registration(self):
        # 检查目标检测工具是否存在
        self.assertIn("detect_objects", TOOL_REGISTRY)

    def test_detect_objects(self):
        # 从工具注册表获取目标检测工具
        detect = TOOL_REGISTRY["detect_objects"]
        result = detect(
            path=self.path,
            conf_threshold=0.5,
            save_image=False,
        )

        # 检查返回类型和关键字段
        self.assertIsInstance(result, dict)
        self.assertIn("total_count", result)
        self.assertIn("class_counts", result)
        self.assertIn("detections", result)
        self.assertIn("performance", result)

        # 当前样图在阈值 0.5 下检测到 4 个人
        self.assertEqual(result["total_count"], 4)
        self.assertEqual(result["class_counts"].get("person", 0), 4)
        self.assertEqual(len(result["detections"]), result["total_count"])

    def test_no_save_image(self):
        detect = TOOL_REGISTRY["detect_objects"]
        result = detect(path=self.path, save_image=False)

        # 关闭保存后，既不返回图片路径，也不产生文件。
        self.assertIsNone(result["output_path"])
        self.assertEqual(result["performance"]["save_image_ms"], 0)
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_save_image(self):
        detect = TOOL_REGISTRY["detect_objects"]
        result = detect(path=self.path, save_image=True)

        # 路径应是可序列化的字符串，并指向临时目录中实际生成的 PNG。
        self.assertIsInstance(result["output_path"], str)
        output = Path(result["output_path"])
        self.assertTrue(output.is_file())
        self.assertEqual(output.parent, self.folder)
        self.assertEqual(output.suffix, ".png")

        # 重新读回标注图，确认它可以解码且尺寸与输入一致。
        saved_image = _image_io.read_image(str(output))
        info = result["image_info"]
        self.assertEqual(saved_image.shape[:2], (info["height"], info["width"]))

    def test_gray_then_detect(self):
        gray_tool = TOOL_REGISTRY["gray_image"]
        detect_tool = TOOL_REGISTRY["detect_objects"]

        # 先生成灰度图，再将它的实际输出路径传给目标检测工具。
        gray_result = gray_tool(path=self.path)
        gray_path = gray_result["output_path"]
        self.assertTrue(Path(gray_path).is_file())
        self.assertEqual(gray_result["channels"], 1)

        result = detect_tool(
            path=gray_path,
            conf_threshold=0.3,
            save_image=False,
        )

        # 灰度图在阈值 0.3 下检测到 3 个人，共 4 个目标。
        self.assertEqual(result["image_info"]["channels"], 1)
        self.assertEqual(result["class_counts"].get("person", 0), 3)
        self.assertEqual(result["total_count"], 4)

        # 目录中应只存在中间灰度图，没有额外的标注图片。
        self.assertIsNone(result["output_path"])
        self.assertEqual(set(self.folder.iterdir()), {Path(gray_path)})


if __name__ == "__main__":
    unittest.main()
