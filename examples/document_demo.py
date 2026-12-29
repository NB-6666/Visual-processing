import sys
from pathlib import Path

import cv2
import numpy as np

# 1. 直接运行脚本时，让 Python 也能找到项目根目录中的工具。
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools._image_io import read_image, save_png
from tools.scan_document import (
    as_bgr, locate_document, order_corners, render_scan, trim_border, warp_document,
)


# 2. 设置图片路径
image_path = PROJECT_ROOT / "images" / "document.jpg"

# 3. 读取原始图片
original = as_bgr(read_image(str(image_path)))

# 4. 获取图片尺寸
height, width = original.shape[:2]

print("原始图片宽度：", width)
print("原始图片高度：", height)
print("原始图片尺寸：", original.shape)
print("原始图片数据类型：", original.dtype)

# 5. 设置图片最长边
max_size = 1000


# 6. 计算缩放比例
scale = min(1.0, max_size / max(width, height))


# 7. 计算新的宽度和高度
new_width = max(1, round(width * scale))

new_height = max(1, round(height * scale))


# 8. 对图片进行等比例缩放
resized = cv2.resize(
    original,
    (new_width, new_height),
    interpolation=cv2.INTER_AREA
)


# 9. 打印缩放后的图片信息
print("缩放比例：", scale)
print("缩放后的尺寸：", resized.shape)


# 10. 保存缩放后的图片
output_path = save_png(
    resized,
   str(image_path),
    "resize"
)


print("保存路径：", output_path)

# 11. 计算坐标还原比例
ratio_x = width / new_width

ratio_y = height / new_height

print("X方向坐标还原比例：", ratio_x)
print("Y方向坐标还原比例：", ratio_y)

# 12. 将缩放后的图片转换为灰度图片
gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)


# 13. 打印灰度图片信息
print("灰度图片尺寸：", gray.shape)


# 14. 保存灰度图片
gray_path = save_png(
    gray,
   str(image_path),
    "gray"
)

print("灰度图片保存路径：", gray_path)

# 15. 设置高斯核大小
kernel_size = (5, 5)

# 16. 设置高斯标准差
sigma_x = 0

# 17. 执行高斯滤波
blurred = cv2.GaussianBlur(
    gray,
    kernel_size,
    sigma_x
)

# 18. 打印滤波后的图片尺寸
print("滤波后的图片尺寸：", blurred.shape)

# 19. 保存滤波结果
blur_path = save_png(
    blurred,
   str(image_path),
    "gaussian"
)

print("高斯滤波图片路径：", blur_path)

# 20. 获取一维高斯核
kernel_1d = cv2.getGaussianKernel(5, 0)

print("一维高斯核：")
print(kernel_1d)

# 21. 生成二维高斯核
kernel_2d = kernel_1d @ kernel_1d.T

print("二维高斯核：")
print(kernel_2d)

# 22. 验证权重之和
print("高斯核权重之和：", np.sum(kernel_2d))

# 23. 计算X方向梯度
sobel_x = cv2.Sobel(
    blurred,
    cv2.CV_64F,
    1,
    0,
    ksize=3
)

# 24. 计算Y方向梯度
sobel_y = cv2.Sobel(
    blurred,
    cv2.CV_64F,
    0,
    1,
    ksize=3
)

# 25. 这些坐标来自当前样图。换小图时跳过固定位置的观察实验。
if new_height > 375 and new_width > 913:
    print("左侧边缘X梯度：", sobel_x[375, 147])
    print("右侧边缘X梯度：", sobel_x[375, 913])
    print("左侧边缘Y梯度：", sobel_y[375, 147])
    print("右侧边缘Y梯度：", sobel_y[375, 913])

    # 26. 提取左侧边缘附近3×3像素区域
    left_pixels = blurred[374:377, 146:149]
    print("左侧边缘像素矩阵：")
    print(left_pixels)

# 27. 将梯度转换为可视化图片
abs_x = cv2.convertScaleAbs(sobel_x)

abs_y = cv2.convertScaleAbs(sobel_y)

# 28. 计算综合梯度幅值
magnitude = np.sqrt(
    sobel_x** 2+sobel_y**2
)

# 转换为可视化图片
magnitude_image = cv2.convertScaleAbs(magnitude)

# 29. 拼接图片进行对比

# 第一行
top = np.hstack((blurred, abs_x))

# 第二行
bottom = np.hstack((abs_y, magnitude_image))

# 上下两行进行拼接
comparison = np.vstack((top, bottom))

print("拼接后的图片尺寸：", comparison.shape)

# 30. 保存Sobel实验对比图片
sobel_path = save_png(
    comparison,
    str(image_path),
    "sobel_comparison"
)

print("Sobel实验结果：", sobel_path)

# 31. 设置Canny阈值
low_threshold = 50

high_threshold = 150

# 32. 执行Canny边缘检测
edges = cv2.Canny(
    blurred,
    low_threshold,
    high_threshold,
    L2gradient=True
)

# 33. 保存Canny边缘检测结果
canny_path = save_png(
    edges,
    str(image_path),
    "canny"
)

print("Canny边缘检测保存路径：", canny_path)

# 34. 创建 3×3 矩形结构元素
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
print("形态学结构元素：")
print(kernel)

# 35. 只在副本上制造两像素缺口，保留 edges 供后面的文档定位使用。
broken_edges = edges.copy()
broken_edges[375:377, 144:151] = 0

# 36. 膨胀让白线变粗，缺口两端就能接触。
dilated = cv2.dilate(broken_edges, kernel, iterations=1)

# 37. 在膨胀结果上腐蚀，让白线变细。
eroded = cv2.erode(dilated, kernel, iterations=1)

# 38. 从同一张断裂图出发，直接做闭运算。
closed = cv2.morphologyEx(broken_edges, cv2.MORPH_CLOSE, kernel)

# 39. 验证两种写法是否逐像素相同。
print("先膨胀再腐蚀与闭运算是否相同：", np.array_equal(eroded, closed))

# 40. 局部放大。最近邻插值保留黑白像素，便于观察缺口。
if new_height >= 380 and new_width >= 151:
    patches = []
    for title, stage in [("原始", edges), ("断裂", broken_edges),
                         ("膨胀", dilated), ("闭运算", closed)]:
        patch = stage[372:380, 144:151]
        print(title, "局部像素：")
        print(patch // 255)
        patches.append(cv2.resize(patch, (140, 160), interpolation=cv2.INTER_NEAREST))
    preview = np.hstack(patches)
    preview_path = save_png(preview, str(image_path), "gap_comparison")
    print("从左到右依次为原始、断裂、膨胀、闭运算：", preview_path)


# 41～43. 轮廓筛选和闭运算重试移到 tools/scan_document.py，供 Agent 复用。
document_contour, corners = locate_document(edges, verbose=True)

# 44. 把轮廓映射回原图，画在副本上，给后续透视矫正保留干净的原图。
if document_contour is None:
    print("未找到符合条件的纸张轮廓，请检查纸边是否完整、纸张占比或 Canny 阈值。")
else:
    scale_xy = np.array([ratio_x, ratio_y])
    original_contour = np.rint(document_contour * scale_xy).astype(np.int32)
    original_corners = np.rint(corners * scale_xy).astype(np.int32)
    print("纸张候选四角（原图坐标，尚未排序）：")
    print(original_corners.reshape(4, 2))

    marked = original.copy()
    cv2.drawContours(marked, [original_contour], -1, (0, 210, 0), 4, cv2.LINE_AA)
    for x, y in original_corners.reshape(4, 2):
        cv2.circle(marked, (x, y), 8, (0, 100, 255), -1, cv2.LINE_AA)
    contour_path = save_png(marked, str(image_path), "contour")
    print("绿色纸张轮廓和橙色角点：", contour_path)

    # 45. 角点按左上、右上、右下、左下排列。保留小数，画标记才需要取整。
    ordered = order_corners(corners * scale_xy)
    print("排序后的原图角点：")
    for label, (x, y) in zip(("左上", "右上", "右下", "左下"), ordered):
        print(f"{label} ({x:.1f}, {y:.1f})")

    # 46～48. 根据对边长度估算输出宽高，将原图四角映射到矩形四角。
    warped = warp_document(original, ordered)
    print("矫正后的完整尺寸：", warped.shape)

    # 49. 样图的纸边有阴影，每边裁去 2%。如果文字靠边可改成 0。
    page = trim_border(warped, trim_percent=2)
    print("裁边后的尺寸：", page.shape)

    # 50. 同一张照片只定位一次，分别保存三种效果。
    for mode in ("color", "gray", "binary"):
        result = render_scan(page, mode)
        scan_path = save_png(result, str(image_path), f"scan_{mode}")
        print(f"{mode} 扫描件：{scan_path}")
