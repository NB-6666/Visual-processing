"""用临时图片和模拟的模型回答测试图片理解，全程不需要 API 密钥。"""

import base64
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

if __name__ == "__main__" and not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import database
from agent import VisionAgent
from tool_registry import TOOL_REGISTRY, TOOL_SCHEMAS, execute_tool
from tools import describe_image as vision


def reply(text, tokens=None, calls=None):
    message = SimpleNamespace(content=text, tool_calls=calls)
    usage = SimpleNamespace(total_tokens=tokens) if tokens is not None else None
    return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


class DescribeImageTests(unittest.TestCase):
    def setUp(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(database, "DB_PATH", folder / "test.db"))
        self.enterContext(patch.object(vision, "check_config"))
        self.client = self.enterContext(patch.object(vision, "OpenAI"))
        self.create = self.client.return_value.__enter__.return_value.chat.completions.create
        self.path = str(folder / "中文 测试.jpg")
        image = np.full((8, 12, 3), 128, dtype=np.uint8)
        Path(self.path).write_bytes(cv2.imencode(".jpg", image)[1].tobytes())
        self.describe = TOOL_REGISTRY["describe_image"]

    def test_registration(self):
        schemas = [s["function"] for s in TOOL_SCHEMAS if s["function"]["name"] == "describe_image"]
        self.assertEqual(len(schemas), 1)
        params = schemas[0]["parameters"]
        self.assertEqual(params["required"], ["path"])
        self.assertTrue(params["properties"]["question"]["default"])
        self.client.assert_not_called()

    def test_image_and_question(self):
        self.create.return_value = reply(" 浅灰色 ", 18)
        result = self.describe(path=self.path, question="画面是什么颜色？")
        self.assertEqual(result, {"description": "浅灰色", "total_tokens": 18})
        text, image = self.create.call_args.kwargs["messages"][0]["content"]
        self.assertEqual(text, {"type": "text", "text": "画面是什么颜色？"})
        header, data = image["image_url"]["url"].split(",", 1)
        self.assertEqual(header, "data:image/png;base64")
        decoded = np.frombuffer(base64.b64decode(data, validate=True), dtype=np.uint8)
        np.testing.assert_array_equal(cv2.imdecode(decoded, -1), vision.read_image(self.path))

    def test_invalid_inputs_do_not_request_model(self):
        with self.assertRaises(ValueError):
            self.describe(path=self.path, question="   ")
        with self.assertRaises(ValueError):
            self.describe(path=self.path + ".missing")
        with patch.object(cv2, "imencode", side_effect=cv2.error("模拟编码失败")):
            with self.assertRaisesRegex(ValueError, "编码失败"):
                self.describe(path=self.path)
        self.client.assert_not_called()

    def test_empty_model_reply(self):
        for response in (SimpleNamespace(choices=[]), reply(None), reply("  ")):
            self.create.return_value = response
            with self.assertRaisesRegex(ValueError, "没有返回描述"):
                self.describe(path=self.path)

    def test_api_error_is_reported_to_agent(self):
        self.create.side_effect = vision.APIError(
            "mock error", request=SimpleNamespace(headers={}), body=None
        )
        fn = SimpleNamespace(name="describe_image", arguments=json.dumps({"path": self.path}))
        result = execute_tool(SimpleNamespace(function=fn))
        self.assertIn("图片分析请求失败", result)
        self.assertNotIn("mock error", result)

    def test_agent_feedback_and_token_count(self):
        # 只模拟模型的决策和回答，注册、执行、回传以及 Token 统计均走实际代码。
        agent = VisionAgent()
        fn = SimpleNamespace(name="describe_image", arguments=json.dumps({"path": self.path}))
        call = SimpleNamespace(id="vision-1", function=fn)
        for tokens, expected in [(18, 30), (None, 12)]:
            with self.subTest(tokens=tokens):
                self.create.return_value = reply("灰色画面", tokens)
                decisions = [reply(None, 7, [call]), reply("画面是灰色的。", 5)]
                with patch.object(agent, "_call_model", side_effect=decisions) as model:
                    answer = agent.chat(f"描述图片 {self.path}")
                self.assertEqual(answer, "画面是灰色的。")
                self.assertEqual(agent.last_tokens, expected)
                feedback = model.call_args.kwargs["messages"][-1]
                self.assertEqual(feedback["tool_call_id"], call.id)
                self.assertEqual(json.loads(feedback["content"])["description"], "灰色画面")
                self.assertNotIn("base64", feedback["content"])


if __name__ == "__main__":
    unittest.main()
