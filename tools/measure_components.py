"""测量二值图中互相分离的前景区域。"""

from typing import Annotated, Literal

import cv2
import numpy as np
from pydantic import Field

from tools import tool
from tools._image_io import read_binary, save_png


# 限制发给模型的明细数量，计数仍覆盖整张图。
DETAIL_LIMIT = 50


@tool
def measure_components(
    path: Annotated[str, Field(min_length=1, description="单通道 0/255 二值图路径")],
    min_area: Annotated[int, Field(ge=1, description="保留区域的最少前景像素数")] = 100,
    foreground: Annotated[Literal["white", "black"], Field(
        description="白色目标选 white，黑色目标选 black"
    )] = "white",
    save_image: Annotated[bool, Field(description="是否保存编号、外接框和质心标注图")] = False,
) -> dict:
    """按 8 连通统计二值图中的区域，测量像素面积、外接框和质心。相接的零件会合并。
    对原始照片先调用 threshold_image。返回总数和最多 50 个最大区域的明细。
    """
    if type(min_area) is not int or min_area < 1:
        raise ValueError("min_area 必须是正整数。")
    if foreground not in ("white", "black") or type(save_image) is not bool:
        raise ValueError("foreground 只能选 white 或 black，save_image 必须是布尔值。")

    # 1. OpenCV 把所有非零像素视为前景。直接传入普通灰度图容易把整幅图连成一片。
    binary = read_binary(path)
    mask = binary if foreground == "white" else 255 - binary

    # 2. 斜对角接触也算连通。编号 0 是背景，stats 每行依次为 x、y、宽、高、面积。
    try:
        count, _, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    except cv2.error as error:
        raise ValueError("连通域分析失败，请检查二值图。") from error

    # 3. 面积只统计前景像素。垫片中间的孔不会计入面积。
    kept = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] >= min_area) + 1
    largest = kept[np.argsort(-stats[kept, cv2.CC_STAT_AREA], kind="stable")[:DETAIL_LIMIT]]
    components = []
    canvas = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR) if save_image else None
    for number, label in enumerate(largest, start=1):
        x, y, width, height, area = stats[label].tolist()
        cx, cy = centers[label].tolist()
        components.append({
            "id": number,
            "area_px": area,
            "bbox_xywh": [x, y, width, height],
            "centroid_xy": [round(cx, 2), round(cy, 2)],
        })

        # 4. 像素坐标从 0 开始，矩形的右下角也包含在框内。
        if canvas is not None:
            color = (80, 205, 30)
            cv2.rectangle(canvas, (x, y), (x + width - 1, y + height - 1), color, 2)
            cv2.drawMarker(canvas, (round(cx), round(cy)), (20, 110, 255),
                           cv2.MARKER_CROSS, 15, 2)
            cv2.putText(canvas, str(number), (x, max(y - 6, 16)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

    output = save_png(canvas, path, "components") if canvas is not None else None
    return {
        "foreground": foreground,
        "min_area": min_area,
        "raw_count": count - 1,
        "total_count": len(kept),
        "filtered_count": count - 1 - len(kept),
        "components": components,
        "details_truncated": len(kept) > DETAIL_LIMIT,
        "output_path": str(output) if output else None,
    }
