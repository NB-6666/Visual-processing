from pathlib import Path
from typing import Annotated

import cv2
import numpy as np
from pydantic import Field


# 兼容 VS Code 直接运行当前文件
if __name__ == "__main__" and not __package__:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


# 导入工具装饰器和公共图像读写函数
from tools import tool
from tools._image_io import read_image, save_png


# 自动注册工具
@tool
def threshold_image(
    path: Annotated[str, Field(
        min_length=1,
        description="需要处理的本地图片完整路径"
    )],

    threshold: Annotated[int, Field(
        ge=0,
        le=255,
        description="二值化阈值，取值范围为0到255，默认127"
    )] = 127

) -> dict:
    """
    将彩色图片或灰度图片进行二值化处理。
    像素值大于阈值时设为白色，否则设为黑色。
    处理结果保存为PNG图片，并返回图片路径和相关信息。
    """

    # 1. 检查阈值是否合法
    # 直接调用函数时也进行参数检查
    if type(threshold) is not int or not 0 <= threshold <= 255:
        raise ValueError("阈值必须是0到255之间的整数")

    # 2. 读取图片
    image = read_image(path)

    # 3. 检查图片的数据类型
    if image.dtype != np.uint8:
        raise ValueError("当前二值化工具只支持uint8类型的图片")

    try:

        # 4. 判断是否需要转换为灰度图
        if image.ndim == 3:

            # 彩色图片转换为灰度图片
            gray = cv2.cvtColor(
                image,
                cv2.COLOR_BGR2GRAY
            )

        else:

            # 已经是灰度图片
            gray = image

        # 5. 执行二值化处理
        ret, binary = cv2.threshold(
            gray,
            threshold,
            255,
            cv2.THRESH_BINARY
        )

    except cv2.error as error:

        raise ValueError(
            "图片二值化处理失败，请检查图片格式"
        ) from error

    # 6. 保存处理后的图片
    output = save_png(
        binary,
        path,
        "threshold"
    )

    # 7. 获取处理后的图片尺寸
    height, width = binary.shape

    # 8. 返回处理结果
    return {
        "output_path": str(output),
        "width": width,
        "height": height,
        "channels": 1,
        "threshold": int(ret),
        "dtype": str(binary.dtype)
    }


# ==================================================
# 独立运行测试
# ==================================================

if __name__ == "__main__":

    # 1. 设置测试图片路径
    path = r"D:\agent\vision\outputs\4_Dancing_Dancing_4_12_gray_98d3876b.png"

    # 2. 设置二值化阈值
    threshold = 150

    try:

        # 3. 调用二值化工具
        result = threshold_image(
            path=path,
            threshold=threshold
        )

        # 4. 打印处理结果
        print("=" * 50)
        print("图片二值化处理成功")
        print("=" * 50)

        for key, value in result.items():
            print(f"{key}: {value}")

        # 5. 重新读取保存后的图片
        binary = read_image(result["output_path"])

        # 6. 检查图片信息
        print("-" * 50)

        print("图片尺寸：", binary.shape)
        print("图片数据类型：", binary.dtype)
        print("所有像素值：", np.unique(binary))

        # 7. 验证是否只包含0和255
        if np.all(np.isin(binary, [0, 255])):
            print("二值化结果验证通过")
        else:
            print("二值化结果验证失败")

        print("=" * 50)

    except (ValueError, OSError) as error:

        print("处理失败：", error)