import base64
from typing import Annotated

import cv2
from openai import OpenAI, APIError
from pydantic import Field

# 兼容在 VS Code 中直接运行这个文件，作为工具导入时不修改路径。
if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import API_KEY, BASE_URL, MODEL, check_config
from tools import tool
from tools._image_io import read_image


@tool
def describe_image(
    path: Annotated[str, Field(min_length=1, description="用户指定要分析的本地图片路径")],
    question: Annotated[
        str, Field(min_length=1, description="用户希望了解的画面内容，例如人物在做什么")
    ] = "请简要描述这张图片。",
) -> dict:
    """将指定图片发送给云端视觉模型，描述场景、人物动作或外观。仅需计数或定位时用 detect_objects。"""
    question = question.strip()
    if not question:
        raise ValueError("图片问题不能为空")

    # 1. 读取图片
    image = read_image(path)

    # 2. 将图片编码为PNG格式
    try:
        ok, png = cv2.imencode(".png", image)
    except cv2.error as e:
        raise ValueError("图片编码失败") from e

    # 3. 检查编码是否成功
    if not ok:
        raise ValueError("图片编码失败")

    # 4. 转换成Base64字符串
    image_base64 = base64.b64encode(png).decode("utf-8")

    # 5. 拼接图片URL
    image_url = f"data:image/png;base64,{image_base64}"

    # 6. 构建多模态消息
    content = [
        {
            "type": "text",
            "text": question
        },
        {
            "type": "image_url",
            "image_url": {
                "url": image_url
            }
        }
    ]

    # 7. 检查模型配置
    check_config()

    # 8. 调用多模态大模型
    try:
        with OpenAI(
            api_key=API_KEY,
            base_url=BASE_URL
        ) as client:

            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": content
                    }
                ],
                stream=False
            )

    except APIError as e:
        raise ValueError(
            "图片分析请求失败，请检查网络和模型配置"
        ) from e

    # 9. 检查模型是否返回了有效的图片描述
    answer = response.choices[0].message.content if response.choices else None
    if not answer or not answer.strip():
        raise ValueError("模型没有返回描述")

    # 10. 获取Token消耗
    total_tokens = None

    if response.usage:
        total_tokens = response.usage.total_tokens

    # 11. 返回结构化结果
    return {
        "description": answer.strip(),
        "total_tokens": total_tokens
    }


if __name__ == "__main__":
    print("describe_image 已加载。本次仅检查导入，未上传图片。")
