
from ultralytics import YOLO
from pathlib import Path



DATA_YAML = (
    r"D:\Geek_Project\datasets\apple_orange_8\data.yaml"
)




MODEL_NAME = r"D:\Geek_Project\pretrained\yolo11n.pt"




EPOCHS = 100
IMAGE_SIZE = 640
BATCH_SIZE = 16
DEVICE = 0
WORKERS = 0



model = YOLO(MODEL_NAME)



results = model.train(
    data=DATA_YAML,

    epochs=EPOCHS,
    imgsz=IMAGE_SIZE,
    batch=BATCH_SIZE,

    device=DEVICE,
    workers=WORKERS,

    project=r"D:\Geek_Project\runs",
    name="apple_orange_yolo11n_clean_v2",

    pretrained=True,
    optimizer="auto",

    patience=20,
    save=True,
    plots=True,

    amp=True,
    cache=False,

    close_mosaic=10,
    seed=42,
    deterministic=True,

    exist_ok=False
)

print("苹果橙子八类别模型训练结束")
