"""把预测掩膜与独立标注逐像素比较。"""

from typing import Annotated, Literal

import numpy as np
from pydantic import Field

from tools import tool
from tools._image_io import read_binary


def _ratio(numerator, denominator):
    # 没有可评估的样本时返回 JSON null，避免把未定义的指标当成 0 分或满分。
    return numerator / denominator if denominator else None


@tool
def evaluate_mask(
    path: Annotated[str, Field(min_length=1, description="预测的 0/255 二值图路径")],
    reference_path: Annotated[str, Field(min_length=1, description="同尺寸且对齐的真实标注二值图路径")],
    foreground: Annotated[Literal["white", "black"], Field(
        description="两张图使用相同前景颜色，白色选 white，黑色选 black"
    )] = "white",
) -> dict:
    """对比二值预测和真实标注，返回像素级精确率、召回率、IoU 和 F1。
    不能用于检测框或标注预览图。分母为零的指标返回 null。
    """
    if foreground not in ("white", "black"):
        raise ValueError("foreground 只能选 white 或 black。")
    value = 255 if foreground == "white" else 0
    predicted = read_binary(path) == value
    actual = read_binary(reference_path) == value
    if predicted.shape != actual.shape:
        raise ValueError("预测图和真实标注的宽高必须一致，请检查裁剪或缩放。")

    # TP 是交集，FP 是多报的像素，FN 是漏掉的像素。
    tp = int(np.count_nonzero(predicted & actual))
    fp = int(np.count_nonzero(predicted)) - tp
    fn = int(np.count_nonzero(actual)) - tp
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": predicted.size - tp - fp - fn,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "iou": _ratio(tp, tp + fp + fn),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
    }
