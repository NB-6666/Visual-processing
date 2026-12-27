import json

from functools import lru_cache
from pathlib import Path
from time import perf_counter
from typing import Annotated

import cv2
import numpy as np

from pydantic import Field


# 获取项目根目录
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# 兼容VS Code直接运行
if __name__ == "__main__" and not __package__:

    import sys

    sys.path.insert(0, str(PROJECT_ROOT))


# 导入工具注册装饰器
from tools import tool

# 导入图片读写函数
from tools._image_io import read_image, save_png

# 设置模型权重文件路径
MODEL_PATH = PROJECT_ROOT / "yolo11n.pt"


@lru_cache(maxsize=1)
def _get_model():
    """首次调用时加载 YOLO，后续调用直接复用缓存中的模型对象。"""
    # 检查模型文件是否存在
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"找不到模型权重文件：{MODEL_PATH}")

    # 延迟导入，避免 Agent 扫描工具时加载推理库。
    from ultralytics import YOLO

    return YOLO(str(MODEL_PATH))


# 自动注册目标检测工具
@tool
def detect_objects(

    path: Annotated[
        str,
        Field(
            min_length=1,
            description="需要进行目标检测的本地图片完整路径"
        )
    ],

    conf_threshold: Annotated[
        float,
        Field(
            ge=0,
            le=1,
            description="目标检测的最低置信度阈值，默认0.5"
        )
    ] = 0.5,

    save_image: Annotated[
        bool,
        Field(
            description=(
                "是否绘制检测框并保存标注图片。"
                "用户只需要查询目标数量或类别时设置为false，"
                "用户需要标注图片时设置为true。"
            )
        )
    ] = True

) -> dict:

    """
    使用YOLO模型检测本地图片中的目标。

    返回目标类别、数量、置信度、检测框坐标、
    检测框面积及各阶段运行耗时。

    当save_image为True时，生成带有检测框的PNG图片，
    并返回output_path。

    当save_image为False时，只返回检测数据，
    output_path为空。
    """

    # 1. 检查置信度阈值
    if isinstance(conf_threshold, bool) or not isinstance(conf_threshold, (int, float)):
        raise ValueError("置信度阈值必须是数字")
    if not 0 <= conf_threshold <= 1:
        raise ValueError("置信度阈值必须在 0 到 1 之间")

    # 检查是否保存图片的参数
    if not isinstance(save_image, bool):
        raise ValueError("save_image必须是布尔类型")

    # 2. 从读取图片开始计时。相邻两个时间点之差是一个阶段的耗时。
    t0 = perf_counter()
    image = read_image(path)
    t1 = perf_counter()

    # 3. 检查图片数据类型
    if image.dtype != np.uint8:
        raise ValueError("当前目标检测工具只支持 uint8 类型的图片")

    # 4. 获取原始图片信息
    image_height, image_width = image.shape[:2]
    channels = 1 if image.ndim == 2 else image.shape[2]

    # 5. 灰度图转换为 BGR 图片
    if channels == 1:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    # 6. BGRA 图片去掉透明通道
    elif channels == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    elif channels != 3:
        raise ValueError("只支持灰度图、BGR 彩色图和 BGRA 图片")

    # 7. 首次加载模型，后续从缓存获取。
    t2 = perf_counter()
    model = _get_model()
    t3 = perf_counter()

    # 8. 测量整个 predict 调用，包括 YOLO 内部的预处理、推理和后处理。
    results = model.predict(
        source=image,
        conf=conf_threshold,
        device="cpu",
        verbose=False,
    )
    t4 = perf_counter()

    # 9. 获取检测结果
    result = results[0]

    # 10. 获取检测框
    boxes = result.boxes

    # 11. 在副本上标注，原图保持不变。
    draw_image = image.copy() if save_image else None
    detections = []
    class_counts = {}
    color = (0, 255, 0)
    labels = []

    # 12. 逐个解析目标，把 Tensor 转成 Python 数值和列表。
    for i in range(len(boxes)):
        class_id = int(boxes.cls[i].item())
        class_name = result.names[class_id]
        confidence = boxes.conf[i].item()
        bbox = boxes.xyxy[i].tolist()

        # 先用原始浮点坐标计算宽高和面积，最后再保留两位小数。
        left, top, right, bottom = bbox
        width = right - left
        height = bottom - top
        area = width * height

        detection = {
            "class_id": class_id,
            "class_name": class_name,
            "confidence": round(confidence, 4),
            "bbox": [round(v, 2) for v in bbox],
            "width": round(width, 2),
            "height": round(height, 2),
            "area": round(area, 2),
        }
        detections.append(detection)
        class_counts[class_name] = class_counts.get(class_name, 0) + 1

        # 13. 只在需要标注图时绘制检测框并记录标签。
        if draw_image is not None:
            x1, y1, x2, y2 = [round(v) for v in bbox]
            cv2.rectangle(draw_image, (x1, y1), (x2, y2), color, 2)
            label = f"{class_name} {confidence:.2f}"
            labels.append((x1, y1, label))

    # 14. 绘制总数和各个目标的标签，最后只保存一次图片。
    total_count = len(detections)

    if draw_image is not None:

        occupied = []
        _draw_label(draw_image, 10, 5, f"Total Objects: {total_count}", (0, 255, 255), occupied)
        for x1, y1, label in labels:
            _draw_label(draw_image, x1, y1, label, color, occupied)

        # 单独统计 PNG 编码和写入文件的时间。没有检测框时也会执行。
        t5 = perf_counter()
        output_path = str(save_png(draw_image, path, "detect"))
        t6 = perf_counter()

    else:

        # 不生成标注图片
        output_path = None

        # 图片保存耗时为0
        t5 = t6 = perf_counter()

    # 15. 两种筛选条件相互独立。没有检测到目标时，两项都返回 None。
    best_detection = max(
        detections, key=lambda item: item["confidence"], default=None
    )
    largest_detection = max(
        detections, key=lambda item: item["area"], default=None
    )

    # 16. 汇总检测信息。
    detection_result = {
        "image_info": {
            "width": image_width,
            "height": image_height,
            "channels": channels,
        },
        "total_count": total_count,
        "class_counts": class_counts,
        "detections": detections,
        "best_detection": best_detection,
        "largest_detection": largest_detection,
        "output_path": output_path,
    }
    t7 = perf_counter()

    # 17. 从秒换算成毫秒。保留原始精度，打印时再控制小数位数。
    detection_result["performance"] = {
        "read_image_ms": (t1 - t0) * 1000,
        "prepare_ms": (t2 - t1) * 1000,
        "get_model_ms": (t3 - t2) * 1000,
        "predict_ms": (t4 - t3) * 1000,
        "postprocess_ms": (t5 - t4) * 1000,
        "save_image_ms": (t6 - t5) * 1000,
        "summary_ms": (t7 - t6) * 1000,
        "total_ms": (t7 - t0) * 1000,
    }
    return detection_result


def _draw_label(image, x, y, text, color, occupied):
    """优先将标签放在框上方，已有文字时尝试框内或再上一行。"""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.6
    (text_width, text_height), baseline = cv2.getTextSize(text, font, scale, 1)
    width = text_width + 10
    height = text_height + baseline + 8
    image_height, image_width = image.shape[:2]
    left = max(0, min(x, image_width - width))
    right = left + width

    # 图片太小或候选位置都被占用时，仍尽量把标签留在画面内。
    top = max(0, min(y - height - 2, image_height - height))
    for candidate in (y - height - 2, y + 2, y - 2 * height - 4):
        if candidate < 0 or candidate + height > image_height:
            continue
        overlaps = any(
            left < x2 and right > x1 and candidate < y2 and candidate + height > y1
            for x1, y1, x2, y2 in occupied
        )
        if not overlaps:
            top = candidate
            break

    occupied.append((left, top, right, top + height))
    cv2.rectangle(image, (left, top), (right, top + height), (25, 25, 25), -1)
    cv2.putText(
        image, text, (left + 5, top + text_height + 4),
        font, scale, color, 1, cv2.LINE_AA,
    )


if __name__ == "__main__":
    import argparse

    # 独立运行时默认使用第五课样图，也可以从命令行传入其他图片。
    parser = argparse.ArgumentParser(description="使用 YOLO 检测本地图片中的目标")
    parser.add_argument(
        "path", nargs="?", help="待检测的图片路径",
        default=(
            r"D:\BaiduNetdiskDownload\wider\WIDER_train\images\2--Demonstration"
            r"\2_Demonstration_Demonstration_Or_Protest_2_55.jpg"
        ),
    )
    parser.add_argument("--conf", type=float, default=0.5, help="置信度阈值，默认 0.5")
    args = parser.parse_args()

    try:
        result = detect_objects(path=args.path, conf_threshold=args.conf)
    except (ValueError, OSError) as error:
        parser.error(str(error))

    print(json.dumps(result, ensure_ascii=False, indent=4, allow_nan=False))
    print("=" * 50)
    print("返回值类型：", type(result))
    print("目标总数量：", result["total_count"])
    print("类别统计：", result["class_counts"])
    print("保存路径：", result["output_path"])
