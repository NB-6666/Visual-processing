from datetime import datetime

from tools import tool


@tool
def get_current_time() -> str:
    """获取电脑当前的本地日期和时间。"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
