"""只把查询功能提供给模型，保存对话仍由 Agent 负责。"""

from typing import Annotated

from pydantic import Field

import database
from tools import tool


@tool
def get_message_count() -> int:
    """统计数据库中的全部聊天消息，包括用户消息和 AI 回复。"""
    return database.get_message_count()


@tool
def search_messages(
    keyword: Annotated[str, Field(min_length=1, description="搜索聊天记录的关键词")],
    limit: Annotated[int, Field(ge=1, le=50, description="最多返回的消息条数")] = 5,
) -> list[dict]:
    """按关键词查询历史聊天记录，从新到旧返回，默认取最近 5 条。"""
    return database.search_messages(keyword, limit)
