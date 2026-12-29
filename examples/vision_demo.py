"""将用户指定的图片发给云端多模态模型。"""

import argparse
import base64
import sys
from pathlib import Path

from openai import OpenAI

# 1. 从 examples 直接启动时也能导入根目录的 config。
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import API_KEY, BASE_URL, MODEL, check_config


def main():
    # 2. 显式选择可上传的图片，不依赖 outputs 中某次运行的随机文件名。
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="允许上传的 PNG、JPEG 或 WebP 图片路径")
    image_path = parser.parse_args().image
    if not image_path.is_file():
        parser.error(f"找不到图片 {image_path}")
    mime = {".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".png": "image/png", ".webp": "image/webp"}.get(image_path.suffix.lower())
    if mime is None:
        parser.error("请选择 PNG、JPEG 或 WebP 图片。")

    # 3. 读取图片的二进制数据
    image_bytes = image_path.read_bytes()

    # 4. 查看数据类型和长度
    print("图片数据类型：", type(image_bytes))
    print("图片数据长度：", len(image_bytes))

    # 5. 将图片转换成 Base64 编码
    image_base64 = base64.b64encode(image_bytes)

    print("编码后的数据类型：", type(image_base64))

    # 6. 将 bytes 转换成字符串
    image_base64 = image_base64.decode("utf-8")

    print("转换后的数据类型：", type(image_base64))

    # 7. 查看字符串前50个字符
    print("Base64 前50个字符：")
    print(image_base64[:50])

    # 8. 拼接成大模型需要的图片格式
    image_url = f"data:{mime};base64,{image_base64}"

    print("图片URL前50个字符：")
    print(image_url[:50])

    # 9. 检查模型配置
    check_config()

    # 10. 创建大模型客户端
    client = OpenAI(
        api_key=API_KEY,
        base_url=BASE_URL
    )

    print("当前使用的模型：", MODEL)

    # 11. 构建多模态消息
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "请描述这张图片，图片中的人在做什么？"
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url": image_url
                    }
                }
            ]
        }
    ]

    # 12. 调用多模态大模型
    print("-" * 50)
    print("正在分析图片……")

    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        stream=False
    )

    # 13. 获取模型回答
    answer = response.choices[0].message.content

    # 14. 输出结果
    print("-" * 50)
    print("模型分析结果：")
    print(answer)

    # 15. 查看 Token 消耗
    if response.usage:
        print("-" * 50)
        print("输入 Token：", response.usage.prompt_tokens)
        print("输出 Token：", response.usage.completion_tokens)
        print("总 Token：", response.usage.total_tokens)


if __name__ == "__main__":
    main()
