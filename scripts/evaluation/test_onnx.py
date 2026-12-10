
from ultralytics import YOLO
from pathlib import Path

MODEL_PATH = Path(
    r"D:\Geek_Project\deployment\onnx\apple_orange_yolo11n.onnx"
)

DATA_YAML = Path(
    r"D:\Geek_Project\datasets\apple_orange_8\data.yaml"
)

model = YOLO(str(MODEL_PATH), task="detect")

print("开始验证 ONNX 模型...")

results = model.val(
    data=str(DATA_YAML),
    imgsz=320,
    batch=1,
    device=0,
    workers=0,
    plots=True
)

print("\n========== ONNX 验证完成 ==========")
print("mAP50:", results.box.map50)
print("mAP50-95:", results.box.map)
print("===================================")
