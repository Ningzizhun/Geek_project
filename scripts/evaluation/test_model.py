
from ultralytics import YOLO


model = YOLO(
 r"D:\Geek_Project\runs\apple_orange_yolo11n_clean_v2\weights\best.pt"
)


metrics = model.val(
    data=r"D:\Geek_Project\datasets\apple_orange_8\data.yaml",
    split="test",
    workers=0,
    device=0,
    plots=True
)


print("\n========== TEST RESULTS ==========")
print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)
print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
print("==================================")
