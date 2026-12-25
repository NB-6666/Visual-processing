from pathlib import Path
from typing import Annotated

from pydantic import Field

# 兼容 VS Code 的“运行 Python 文件”。正常作为模块导入时不修改路径。
if __name__ == "__main__" and not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import tool
from tools._image_io import read_image


@tool
def get_image_info(
    path: Annotated[str, Field(min_length=1, description="用户提供的本地图片路径")],
) -> dict:
    """获取图片的宽度、高度、通道数和数据类型。"""
    image = read_image(path)
    height, width = image.shape[:2]
    channels = image.shape[2] if image.ndim == 3 else 1

    return {
        "width": width,
        "height": height,
        "channels": channels,
        "dtype": str(image.dtype),
    }


if __name__ == "__main__":
    from pydantic import TypeAdapter

    print(TypeAdapter(get_image_info).json_schema())
