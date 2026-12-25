import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

import database
from tool_registry import TOOL_REGISTRY, TOOL_SCHEMAS, build_registry, execute_tool


def call_tool(name, **arguments):
    """模拟模型发来的工具请求，无需调用 API。"""
    function = SimpleNamespace(name=name, arguments=json.dumps(arguments))
    return execute_tool(SimpleNamespace(function=function))


class RegistryTests(unittest.TestCase):
    def setUp(self):
        # 临时数据库、测试图片会在每次测试结束后一起清理。
        folder = self.enterContext(TemporaryDirectory(dir=Path(__file__).parent))
        self.folder = Path(folder)
        self.enterContext(patch.object(database, "DB_PATH", self.folder / "test.db"))
        database.init_db()

    def test_registry_matches_schemas(self):
        names = [item["function"]["name"] for item in TOOL_SCHEMAS]
        self.assertCountEqual(names, TOOL_REGISTRY.keys())
        for name in ("get_current_time", "get_message_count", "search_messages", "get_image_info"):
            self.assertIn(name, names)

    def test_generated_parameters(self):
        schemas = {item["function"]["name"]: item["function"] for item in TOOL_SCHEMAS}
        image = schemas["get_image_info"]["parameters"]
        self.assertIn("path", image["required"])
        path = image["properties"]["path"]
        self.assertEqual(path["type"], "string")
        self.assertTrue(path["description"].strip())

        search = schemas["search_messages"]["parameters"]
        self.assertNotIn("limit", search["required"])
        limit = search["properties"]["limit"]
        self.assertEqual(limit["default"], 5)
        self.assertEqual(limit["minimum"], 1)
        self.assertEqual(limit["maximum"], 50)

    def test_duplicate_tool(self):
        def same_name() -> int:
            return 1

        with self.assertRaisesRegex(ValueError, "same_name"):
            build_registry([same_name, same_name])

    def test_strict_arguments(self):
        # 不能把模型传来的字符串或布尔值当成整数使用。
        for limit in ("2", True, 0, 51):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                TOOL_REGISTRY["search_messages"](keyword="图片", limit=limit)

    def test_database_tools(self):
        database.save_turn("学习机器视觉", "先读一张图片")
        self.assertEqual(json.loads(call_tool("get_message_count")), 2)
        rows = json.loads(call_tool("search_messages", keyword="视觉"))
        self.assertEqual(rows, [{"role": "user", "content": "学习机器视觉"}])

    def test_image_with_chinese_path(self):
        # 高和宽故意不同，便于发现顺序写反的情况。
        path = self.folder / "中文 测试图.png"
        image = np.zeros((5, 8, 3), dtype=np.uint8)
        ok, encoded = cv2.imencode(".png", image)
        self.assertTrue(ok)
        path.write_bytes(encoded.tobytes())
        info = json.loads(call_tool("get_image_info", path=str(path)))
        self.assertEqual(info["width"], 8)
        self.assertEqual(info["height"], 5)
        self.assertEqual(info["channels"], 3)

    def test_invalid_calls_return_text(self):
        broken = self.folder / "损坏.png"
        broken.write_bytes(b"not an image")
        for name, args in [
            ("get_image_info", {"path": str(self.folder / "不存在.png")}),
            ("get_image_info", {"path": str(broken)}),
            ("get_image_info", {}),
            ("search_messages", {"keyword": "视觉", "limit": 0}),
            ("unknown_tool", {}),
        ]:
            with self.subTest(name=name, args=args):
                result = call_tool(name, **args)
                self.assertIsInstance(result, str)
                self.assertTrue(result.strip())
                self.assertNotEqual(result, "[]")
