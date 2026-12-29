import argparse
import json
import sys
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))

from ultralytics import YOLO
from tools._image_io import read_image, save_png

parser = argparse.ArgumentParser(description="使用本地 YOLO11n 查看检测框和分类统计")
parser.add_argument(
    "image", nargs="?", help="待检测图片路径，省略时使用原来的 WIDER 样图",
    default=r"D:\BaiduNetdiskDownload\wider\WIDER_train\images\2--Demonstration\2_Demonstration_Demonstration_Or_Protest_2_55.jpg",
)
path = parser.parse_args().image
if not Path(path).is_file():
    parser.error("找不到样图，请在脚本名后传入本地图片路径。")

# 1. 加载预训练模型
model_path = PROJECT_ROOT / "yolo11n.pt"
if not model_path.is_file():
    parser.error(f"找不到本地模型权重 {model_path}")
model = YOLO(str(model_path))

# 2～3. 读取命令行指定的图片或默认样图
image = read_image(path)

# 4. 查看图片信息
print("图片形状：", image.shape)
print("图片类型：", image.dtype)

# 5. 灰度图转换为三通道BGR图片
if image.ndim == 2:

    image = cv2.cvtColor(
        image,
        cv2.COLOR_GRAY2BGR
    )

print("转换后的图片形状：", image.shape)

# 6. 执行目标检测
results = model.predict(
    source=image,
    conf=0.5,
    device="cpu",
    verbose=False
)

# 7. 查看返回结果
print("results的类型：", type(results))

print("results的长度：", len(results))

# 8. 获取第一张图片的检测结果
result = results[0]

print("result的类型：", type(result))

# 9. 获取检测框
boxes = result.boxes

print("检测到的目标数量：", len(boxes))

# 10. 打印原始检测框数据
print("检测框数据：")
print(boxes.data)

# 11. 查看检测框数据的属性
print("-" * 50)

print("数据类型：", type(boxes.data))

print("数据形状：", boxes.data.shape)

print("数据维度：", boxes.data.ndim)

print("元素类型：", boxes.data.dtype)

print("所在设备：", boxes.data.device)

# 12. 分别获取检测结果
print("-" * 50)

print("检测框坐标：", boxes.xyxy)

print("中心点和宽高：", boxes.xywh)

print("目标置信度：", boxes.conf)

print("目标类别编号：", boxes.cls)

# 13. 查看类别名称映射表
print("-" * 50)

print("类别映射表：", result.names)

print("类别数量：", len(result.names))

# 14. 遍历所有检测到的目标
print("-" * 50)

draw_image = image.copy()

# 创建空列表，用于保存所有目标的详细信息
detections = []

# 创建空字典，用于统计每种类别的数量
class_counts = {}

for i in range(len(boxes)):

    # 获取类别编号
    class_id = int(boxes.cls[i].item())

    # 获取类别名称
    class_name = result.names[class_id]

    # 获取置信度
    confidence = boxes.conf[i].item()

    # 获取检测框坐标
    bbox = boxes.xyxy[i].tolist()

    # 获取检测框原始坐标
    left, top, right, bottom = bbox

    # 计算检测框宽度
    width = right - left

    # 计算检测框高度
    height = bottom - top

    # 计算检测框面积
    area = width * height

        # 创建当前目标的信息字典
    detection = {
        "class_id": class_id,
        "class_name": class_name,
        "confidence": round(confidence, 4),
        "bbox": [round(v, 2) for v in bbox],
        "width": round(width, 2),
        "height": round(height, 2),
        "area": round(area, 2)
    }

        # 将当前目标添加到检测结果列表中
    detections.append(detection)

        # 统计每种类别的数量
    class_counts[class_name] = class_counts.get(class_name, 0) + 1

        # 提取检测框坐标，并转换为整数
    x1, y1, x2, y2 = [round(v) for v in bbox]

    print("左上角坐标：", x1, y1)

    print("右下角坐标：", x2, y2)

        # 设置检测框颜色，绿色
    color = (0, 255, 0)

    # 绘制目标检测框
    cv2.rectangle(
        draw_image,
        (x1, y1),
        (x2, y2),
        color,
        2
    )
    label = f"{class_name} {confidence:.2f}"

    # 设置文字的横坐标
    text_x = x1

    # 判断检测框上方是否有足够的空间
    if y1 >= 35:

        text_y = y1 - 10

    else:

        text_y = y1 + 25

    # 绘制类别名称和置信度
    cv2.putText(
        draw_image,
        label,
        (text_x, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
        cv2.LINE_AA
    )

    # 打印目标信息
    print("目标编号：", i + 1)

    print("类别编号：", class_id)

    print("类别名称：", class_name)

    print("置信度：", round(confidence, 4))

    print("检测框坐标：", bbox)

    print(bbox[0])

    print("-" * 50)

# 16. 统计检测到的目标数量
total_count = len(boxes)

# 生成总数显示文字
text = f"Total Objects: {total_count}"

# 设置总数文字颜色，黄色
count_color = (0, 255, 255)

# 绘制检测目标总数
cv2.putText(
    img=draw_image,
    text=text,
    org=(15, 35),
    fontFace=cv2.FONT_HERSHEY_SIMPLEX,
    fontScale=0.8,
    color=count_color,
    thickness=2,
    lineType=cv2.LINE_AA
)

# 17. 保存目标检测结果
output_path = save_png(
    draw_image,
    path,
    "detect"
)

# 获取图片信息
image_height, image_width, channels = image.shape



# 18. 构建完整的检测结果
detection_result = {

    "image_info": {
        "width": image_width,
        "height": image_height,
        "channels": channels
    },

    "total_count": total_count,

    "class_counts": class_counts,

    "detections": detections,

    "output_path": str(output_path)
}

# 19. 将检测结果转换为JSON字符串
result_json = json.dumps(
    detection_result,
    ensure_ascii=False,
    indent=4,
    allow_nan=False
)

# 20. 打印结构化检测结果
print("=" * 50)

print("YOLO结构化检测结果")

print(result_json)

print("=" * 50)

print("目标检测完成")

print("检测到的目标数量：", len(boxes))

print("检测结果保存路径：", output_path)

# 获取指定类别的数量
person_count = class_counts.get("person", 0)

car_count = class_counts.get("car", 0)

print("人物数量：", person_count)

print("汽车数量：", car_count)

# 找出置信度最高的目标
best_detection = max(
    detections,
    key=lambda item: item["confidence"],
    default=None
)

if best_detection is not None:

    print("置信度最高的目标：", best_detection["class_name"])

    print("最高置信度：", best_detection["confidence"])

    print("检测框坐标：", best_detection["bbox"])

else:

    print("未检测到任何目标")
