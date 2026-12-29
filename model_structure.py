from ultralytics import YOLO

model = YOLO("yolo11n.pt")

model.info()

for i, layer in enumerate(model.model.model):

    print(
        i,
        type(layer).__name__,
        layer.f
    )
print("模型的检测步长：")

print(model.model.stride)