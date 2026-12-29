"""视觉工具共用的图片读写函数。文件名以 _ 开头，注册表会跳过它。"""

from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"


def read_image(path: str) -> np.ndarray:
    """支持中文路径，保留灰度图、透明通道和原始位深。"""
    file = Path(path)
    if not file.is_file():
        raise ValueError("找不到图片文件，请检查路径。")

    try:
        data = np.fromfile(file, dtype=np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED) if data.size else None
    except OSError as error:
        raise ValueError("无法读取图片文件，请检查访问权限。") from error
    except cv2.error as error:
        raise ValueError("OpenCV 无法解码这张图片。") from error

    if image is None:
        raise ValueError("图片为空、已损坏或格式不支持。")
    return image


def read_binary(path: str) -> np.ndarray:
    """只接受明确的二值掩膜，避免把普通灰度图中所有非零像素都当成目标。"""
    image = read_image(path)
    if (image.ndim != 2 or image.dtype != np.uint8
            or np.any((image != 0) & (image != 255))):
        raise ValueError("需要单通道、8 位、仅含 0 或 255 的二值图，请先调用 threshold_image。")
    return image


def save_png(image: np.ndarray, source_path: str, operation: str) -> Path:
    """将处理结果另存为 PNG，返回供下一个工具使用的完整路径。"""
    if image.dtype not in (np.uint8, np.uint16):
        raise ValueError("PNG 输出仅支持 8 位或 16 位无符号整数图片。")
    try:
        ok, encoded = cv2.imencode(".png", image)
    except cv2.error as error:
        raise ValueError("OpenCV 无法将结果编码为 PNG。") from error
    if not ok:
        raise ValueError("图片编码失败。")

    OUTPUT_DIR.mkdir(exist_ok=True)
    stem = Path(source_path).stem[:80]
    output = OUTPUT_DIR / f"{stem}_{operation}_{uuid4().hex[:8]}.png"
    # xb 仅新建，重名时不会覆盖已有图片。
    with output.open("xb") as file:
        file.write(encoded.tobytes())
    return output
