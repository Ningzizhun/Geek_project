
from pathlib import Path
from ultralytics import YOLO


MODEL_PATH = Path(
    r"D:\Geek_Project\runs\apple_orange_yolo11n_clean_v2\weights\best.pt"
)


OUTPUT_DIR = Path(r"D:\Geek_Project\deployment\onnx")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


if not MODEL_PATH.exists():
    raise FileNotFoundError(f"模型不存在：{MODEL_PATH}")


model = YOLO(str(MODEL_PATH))


onnx_path = model.export(
    format="onnx",
    imgsz=320,
    batch=1,
    dynamic=False,
    simplify=True,
    opset=17,
    device=0
)


import shutil

onnx_path = Path(onnx_path)
target_path = OUTPUT_DIR / "apple_orange_yolo11n.onnx"
shutil.copy2(onnx_path, target_path)

print("\n========== ONNX 导出完成 ==========")
print("模型路径：", target_path)
print("文件大小：", round(target_path.stat().st_size / 1024 / 1024, 2), "MB")
print("===================================")
