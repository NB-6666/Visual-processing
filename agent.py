import json

from openai import OpenAI

from config import API_KEY, BASE_URL, MODEL, MAX_STEPS, HISTORY_TURNS, check_config
from prompts import SYSTEM_PROMPT
from database import init_db, load_messages, save_turn
from tool_registry import TOOL_REGISTRY, TOOL_SCHEMAS, execute_tool


def _print_tool_call(tool_call):
    """显示模型选择的工具及参数，实际的参数校验由 execute_tool 负责。"""
    print("-" * 50)
    print("工具调用ID：", tool_call.id)
    print("大模型选择的工具：", tool_call.function.name)
    print("大模型生成的参数：")
    arguments = tool_call.function.arguments
    try:
        arguments_dict = json.loads(arguments)
        print(json.dumps(arguments_dict, ensure_ascii=False, indent=4))
    except (json.JSONDecodeError, TypeError):
        print("工具参数格式异常：", arguments)


def _parse_tool_result(tool_content):
    """解码工具返回值，普通文本和错误消息保留原样。"""
    try:
        return json.loads(tool_content)
    except (json.JSONDecodeError, TypeError):
        return tool_content


def _print_tool_result(tool_name, result):
    """在终端显示结果，目标检测只显示摘要。"""
    print("工具执行结果：")
    if tool_name == "detect_objects" and isinstance(result, dict):
        print("检测目标数量：", result.get("total_count"))
        print("类别统计：", result.get("class_counts"))
        print("保存路径：", result.get("output_path"))
        performance = result.get("performance")
        if isinstance(performance, dict):
            total_ms = performance.get("total_ms")
            if isinstance(total_ms, (int, float)):
                print(f"运行耗时 {total_ms:.2f} ms")
    else:
        print(result)


class VisionAgent:
    def __init__(self):
        init_db()

        # 第一次对话时再创建客户端，云端工具 describe_image 单独创建客户端。
        self.client = None

        # 设置模型名称
        self.model = MODEL

        # 设置最大执行轮数
        self.max_steps = MAX_STEPS

        # 记录最近一次任务的Token消耗
        self.last_tokens = 0

        # 加载工具列表
        self.tools = TOOL_REGISTRY.copy()

        # 初始化对话上下文
        self.messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            }
        ]

        # 加载数据库中的历史记录
        self.messages.extend(load_messages(limit=2 * HISTORY_TURNS))

    def run_tool(self, tool_name, **kwargs):
        """按名称查找工具，再把参数交给对应的函数。"""
        tool = self.tools.get(tool_name)
        if tool is None:
            raise ValueError(f"未注册的工具：{tool_name}")
        return tool(**kwargs)

    def _call_model(self, messages, tool_choice="auto"):
        if self.client is None:
            check_config()
            self.client = OpenAI(api_key=API_KEY, base_url=BASE_URL)

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            tools=TOOL_SCHEMAS,
            tool_choice=tool_choice,
            stream=False,
            extra_body={
                "thinking": {
                    "type": "disabled"
                }
            }
        )
        return response

    def _run_agent_loop(self, user_input):
        """执行一次完整的Agent任务，返回最终回答和Token消耗。"""

        # 1. 创建本次任务的临时上下文
        tool_messages = self.messages.copy()

        tool_messages.append({
            "role": "user",
            "content": user_input
        })

        # 2. 初始化Token统计
        total_tokens = 0

        # 3. Agent决策循环
        for step in range(self.max_steps):

            print(f"\n正在执行第 {step + 1} 轮决策")

            # 判断是否为最后一轮
            is_last_step = step == self.max_steps - 1

            # 4. 调用大模型
            response = self._call_model(
                messages=tool_messages,
                tool_choice="none" if is_last_step else "auto"
            )

            # 5. 累计Token消耗
            if response.usage:
                total_tokens += response.usage.total_tokens

            # 6. 获取模型返回的消息
            if not response.choices:
                return None, total_tokens
            message = response.choices[0].message

            # 7. 不需要调用工具，返回最终回答
            if not message.tool_calls:

                return message.content, total_tokens

            # 8. 防止超过最大执行轮数
            if is_last_step:

                print("已达到最大执行轮数")

                break

            # 9. 保存大模型的工具调用请求
            tool_messages.append(message)

            # 10. 遍历并执行所有工具
            for tool_call in message.tool_calls:
                _print_tool_call(tool_call)
                tool_content = execute_tool(tool_call, self.tools)
                tool_name = tool_call.function.name
                result = _parse_tool_result(tool_content)
                _print_tool_result(tool_name, result)
                # 图片理解会额外请求一次视觉模型，外层对话的 usage 不包含这笔用量。
                if tool_name == "describe_image" and isinstance(result, dict):
                    tokens = result.get("total_tokens")
                    if type(tokens) is int and tokens > 0:
                        total_tokens += tokens
                print("-" * 50)

                # 11. 将工具执行结果反馈给大模型
                tool_messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": tool_content
                })

        # 12. 循环结束后仍未取得有效回答
        return None, total_tokens

    def _save_history(self, user_input, answer):

        # 1. 保存到SQLite数据库
        save_turn(user_input, answer)

        # 2. 更新内存中的聊天记录
        self.messages.extend([
            {
                "role": "user",
                "content": user_input
            },
            {
                "role": "assistant",
                "content": answer
            }
        ])
        # 始终保留第一条系统提示，淘汰较早的对话。
        excess = len(self.messages) - 1 - 2 * HISTORY_TURNS
        if excess > 0:
            del self.messages[1:1 + excess]

    def chat(self, user_input):
        self.last_tokens = 0
        user_input = user_input.strip()
        if not user_input:
            return None

        answer, self.last_tokens = self._run_agent_loop(user_input)
        if not answer or not answer.strip():
            return None

        self._save_history(user_input, answer)
        return answer


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="离线测试数据库和图片工具")
    parser.add_argument("image", nargs="?", help="可选的本地图片路径")
    args = parser.parse_args()

    agent = VisionAgent()
    count = agent.run_tool("get_message_count")
    print(f"已保存的消息数：{count}")
    if args.image:
        try:
            print(agent.run_tool("get_image_info", path=args.image))
        except (OSError, ValueError) as error:
            parser.error(str(error))
