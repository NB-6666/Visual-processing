"""本地单页文档扫描。与 examples/document_demo.py 共用定位、矫正和增强函数。"""

from typing import Annotated, Literal

import cv2
import numpy as np
from pydantic import Field

from tools import tool
from tools._image_io import read_image, save_png


def as_bgr(image):
    """统一为 8 位 BGR，让标注颜色和输出通道数保持一致。"""
    if image.dtype != np.uint8:
        raise ValueError("文档扫描仅支持 8 位图片。")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def find_document(edge_map, min_area_ratio=0.10, *, verbose=False):
    """在边缘图中寻找一个足够大的凸四边形，返回轮廓与四角。"""
    # 41. 沿白线提取最外层轮廓，直线段只保留端点。
    contours, _ = cv2.findContours(
        edge_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    # 42. 按轮廓围住的面积从大到小排列，单位为缩放图上的像素²。
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    if verbose:
        print("外轮廓数量：", len(contours))
        for index, contour in enumerate(contours[:5], start=1):
            print(f"第 {index} 个轮廓的面积：{cv2.contourArea(contour):.1f} 像素²")

    # 43. 假设纸张至少占画面 10%。允许在周长的 2% 范围内简化轮廓。
    min_area = min_area_ratio * edge_map.size
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            break
        perimeter = cv2.arcLength(contour, True)
        corners = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(corners) == 4 and cv2.isContourConvex(corners):
            return contour, corners
    return None, None


def locate_document(edges, *, verbose=False):
    """完整纸边优先，找不到时才尝试闭运算，减少纸边与阴影粘连。"""
    contour, corners = find_document(edges, verbose=verbose)
    if contour is None:
        if verbose:
            print("原始边缘未找到纸张，尝试闭运算修复小缺口。")
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        repaired = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        contour, corners = find_document(repaired, verbose=verbose)
    return contour, corners


def order_corners(corners):
    """按左上、右上、右下、左下排列，适合正向拍摄的平面纸张。"""
    # 45. 先绕中心顺时针排一圈，再选 x+y 最小的点为起点。
    # 四个点各用一次，避免分别取四次极值时重复选中同一个角。
    points = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    offsets = points - points.mean(axis=0)
    angles = np.arctan2(offsets[:, 1], offsets[:, 0])
    ring = points[np.argsort(angles)]
    if not cv2.isContourConvex(ring):
        raise ValueError("纸张角点重合或无法围成凸四边形。")
    start = np.argmin(ring.sum(axis=1))
    return np.roll(ring, -start, axis=0)


def warp_document(original, ordered):
    """用原图四角计算透视变换，按较长的对边估算输出分辨率。"""
    # 46. 用勾股定理计算两点间距离。像素 0 到像素 99 跨 99 个间隔。
    tl, tr, br, bl = ordered
    width = round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))) + 1
    height = round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))) + 1
    if min(width, height) < 2:
        raise ValueError("文档太小，无法进行透视矫正。")

    # 47. 目标矩形的角点顺序必须与原图一一对应。
    target = np.float32([
        [0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1],
    ])
    matrix = cv2.getPerspectiveTransform(ordered, target)
    # 48. 直接从原图取样，保留小字细节。
    return cv2.warpPerspective(original, matrix, (width, height))


def trim_border(warped, trim_percent):
    """第 49 步。可选裁边，按宽、高分别计算左右、上下的裁剪像素数。"""
    h, w = warped.shape[:2]
    dx = round(w * trim_percent / 100)
    dy = round(h * trim_percent / 100)
    return warped[dy:h - dy, dx:w - dx]


def render_scan(warped, mode):
    """第 50 步。根据需要转灰度或自适应二值化。"""
    if mode == "color":
        return warped
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    if mode == "gray":
        return gray
    # 按局部亮度设置阈值，保留比周围纸面明显更暗的笔画。
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, 8
    )


@tool
def scan_document(
    path: Annotated[str, Field(min_length=1, description="本地单页文档照片路径")],
    mode: Annotated[Literal["color", "gray", "binary"], Field(
        description="color 彩色，gray 灰度，binary 黑白扫描"
    )] = "binary",
    max_size: Annotated[int, Field(
        ge=300, le=3000, description="定位用缩略图的最长边，矫正时使用原图"
    )] = 1000,
    trim_percent: Annotated[int, Field(
        ge=0, le=5, description="矫正后每边裁掉的百分数，默认 0 保留全页，有黑边时可选 1"
    )] = 0,
) -> dict:
    """本地定位平整纸张、去除周围背景并做透视矫正，返回扫描件 PNG 路径。不识别文字。"""
    if mode not in ("color", "gray", "binary"):
        raise ValueError("请选择 color、gray 或 binary 模式。")
    if type(max_size) is not int or not 300 <= max_size <= 3000:
        raise ValueError("max_size 必须是 300 到 3000 之间的整数。")
    if type(trim_percent) is not int or not 0 <= trim_percent <= 5:
        raise ValueError("trim_percent 必须是 0 到 5 之间的整数。")
    try:
        original = as_bgr(read_image(path))
        height, width = original.shape[:2]
        scale = min(1.0, max_size / max(width, height))
        w, h = max(1, round(width * scale)), max(1, round(height * scale))
        resized = cv2.resize(original, (w, h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, 50, 150, L2gradient=True)
        _, corners = locate_document(edges)
        if corners is None:
            raise ValueError("未找到完整纸张，请让四角入镜，增大纸张占比或提高背景对比度。")

        ordered = order_corners(corners * [width / w, height / h])
        warped = warp_document(original, ordered)
        result = render_scan(trim_border(warped, trim_percent), mode)
    except cv2.error as error:
        raise ValueError("OpenCV 文档扫描失败，请检查图片尺寸和纸张边界。") from error

    output = save_png(result, path, f"scan_{mode}")
    return {
        "success": True,
        "document_detected": True,
        "mode": mode,
        "original_width": width, "original_height": height,
        "output_width": result.shape[1], "output_height": result.shape[0],
        "trim_percent": trim_percent,
        "corners": ordered.astype(float).round(2).tolist(),
        "output_path": str(output),
    }
