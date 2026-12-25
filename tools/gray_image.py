from pathlib import Path
from typing import Annotated

import cv2
from pydantic import Field


if __name__ == "__main__" and not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools import tool
from tools._image_io import read_image, save_png


@tool
def gray_image(
    path: Annotated[str, Field(min_length=1, description="需要转换的本地图片路径")],
) -> dict:
    """将图片转为单通道灰度图，忽略透明通道，另存为 PNG 并返回 output_path。"""
    # 1. 读取原图，得到 NumPy 数组。
    image = read_image(path)

    # 2. 灰度图已经是二维数组。彩色图由 OpenCV 按 BGR 顺序计算亮度。
    if image.ndim == 2:
        gray = image
    else:
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        except cv2.error as error:
            raise ValueError("当前图片的通道数或数据类型不支持灰度转换。") from error

    # 3. 保存到 outputs，原图保持不变。
    output = save_png(gray, path, "gray")

    # 4. 返回路径和图片信息，后续工具可以继续处理这张灰度图。
    height, width = gray.shape
    return {
        "output_path": str(output),
        "width": width,
        "height": height,
        "channels": 1,
        "dtype": str(gray.dtype),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="本地灰度转换，无需调用大模型")
    parser.add_argument("path", nargs="?", help="原图路径")
    args = parser.parse_args()
    path = args.path or input("请输入本地图片路径：").strip().strip('"')
    try:
        print(gray_image(path))
    except (ValueError, OSError) as error:
        parser.error(str(error))
