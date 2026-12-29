"""离线实验：改变亮度阈值、最小面积和垫片间距，观察计数变化。"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tool_registry import TOOL_REGISTRY
from tools._image_io import read_image, save_png


def make_sample(touching=False, *, ground_truth=False):
    """按已知几何位置生成样图或无噪声的真实标注，标注与待测阈值无关。"""
    background = 0 if ground_truth else 32
    image = np.full((320, 480), background, dtype=np.uint8)
    for y in (85, 235):
        for x in (80, 240, 400):
            brightness = 145 if (x, y) == (400, 235) else 215
            if touching and (x, y) == (240, 85):
                x = 180  # 与左边的垫片相距两个半径，刚好接触。
            cv2.circle(image, (x, y), 50, 255 if ground_truth else brightness, -1)
            cv2.circle(image, (x, y), 21, background, -1)
    if not ground_truth:
        for point in [(160, 160), (325, 55), (315, 270)]:
            cv2.circle(image, point, 3, 225, -1)
    return image


def run_demo(threshold=127, min_area=100, touching=False):
    # 与 Agent 使用相同的工具注册表和参数校验，无需模型或数据库。
    sample = make_sample(touching)
    source = str(save_png(sample, "washers.png", "sample"))
    reference = str(save_png(make_sample(touching, ground_truth=True), "washers.png", "truth"))
    binary = TOOL_REGISTRY["threshold_image"](path=source, threshold=threshold)
    metrics = TOOL_REGISTRY["evaluate_mask"](path=binary["output_path"], reference_path=reference)
    result = TOOL_REGISTRY["measure_components"](
        path=binary["output_path"], min_area=min_area, save_image=True,
    )

    print("样图中有 6 个垫片，另有 3 粒亮噪点。")
    print(f"阈值 {threshold}，最小面积 {min_area} px，左上两个垫片{'接触' if touching else '分离'}")
    print(f"原始区域 {result['raw_count']}，过滤 {result['filtered_count']}，"
          f"保留 {result['total_count']}，计数偏差 {result['total_count'] - 6:+d}")
    print(f"面积过滤前的分割 IoU {metrics['iou']:.2%}，"
          f"误报 {metrics['fp']} 像素，漏报 {metrics['fn']} 像素")
    for item in result["components"]:
        print(f"#{item['id']}  面积 {item['area_px']} px  "
              f"外接框 {item['bbox_xywh']}  质心 {item['centroid_xy']}")

    # 三幅图并排展示，便于定位问题是发生在二值化还是计数阶段。
    mask = read_image(binary["output_path"])
    marked = read_image(result["output_path"])
    panels = [
        (cv2.cvtColor(sample, cv2.COLOR_GRAY2BGR), "01   Input   /   6 washers"),
        (cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), f"02   Gray > {threshold}   /   {result['raw_count']} regions"),
        (marked, f"03   Area >= {min_area} px   /   {result['total_count']} kept"),
    ]
    preview = np.full((392, 1488, 3), (37, 30, 24), dtype=np.uint8)
    for i, (image, title) in enumerate(panels):
        left = 12 + i * 492
        preview[60:380, left:left + 480] = image
        cv2.putText(preview, title, (left + 6, 39), cv2.FONT_HERSHEY_SIMPLEX,
                    0.75, (195, 236, 245), 2, cv2.LINE_AA)
    print("原图", source)
    print("真实标注", reference)
    print("二值图", binary["output_path"])
    print("标注图", result["output_path"])
    print("对照图", save_png(preview, "washers.png", "preview"))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold", type=int, default=127, help="二值化阈值，0 到 255")
    parser.add_argument("--min-area", type=int, default=100, help="最少前景像素数")
    parser.add_argument("--touching", action="store_true", help="让左上两个垫片相接")
    args = parser.parse_args()
    try:
        run_demo(args.threshold, args.min_area, args.touching)
    except (ValueError, OSError) as error:
        parser.error(str(error))
