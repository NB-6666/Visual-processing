import os
from pathlib import Path

from dotenv import load_dotenv


load_dotenv(Path(__file__).with_name(".env"))

API_KEY = os.getenv("DEEPSEEK_API_KEY")
BASE_URL = os.getenv("DEEPSEEK_BASE_URL")
MODEL = os.getenv("DEEPSEEK_MODEL")

MAX_STEPS = 5
# 只限制发给模型的最近对话轮数，数据库仍保留所有记录。
HISTORY_TURNS = 10


def check_config():
    """只在使用 DeepSeek 时检查配置，本地工具可以离线运行。"""
    if not API_KEY or not BASE_URL or not MODEL:
        raise ValueError("请检查 .env 中的 DEEPSEEK_API_KEY、DEEPSEEK_BASE_URL 和 DEEPSEEK_MODEL。")
