
from pathlib import Path
from ultralytics import YOLO

from fruit_output_mapper import map_detection



# 1. 模型路径


MODEL_PATH = Path(
    r"D:\Geek_Project\runs\apple_orange_yolo11n_clean_v2\weights\best.pt"
)

# 推理参数
IMAGE_SIZE = 320
CONF_THRESHOLD = 0.25



# 2. 加载模型


def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"模型文件不存在：{MODEL_PATH}"
        )

    print("正在加载 YOLO 模型...")

    model = YOLO(str(MODEL_PATH))

    print("模型加载成功")
    print("模型类别：", model.names)

    return model



# 3. 执行图片检测


def run_inference(model, image_path):

    image_path = Path(image_path)

    if not image_path.exists():
        print("图片不存在：", image_path)
        return

    print("\n正在检测图片：", image_path)

    results = model.predict(
        source=str(image_path),
        imgsz=IMAGE_SIZE,
        conf=CONF_THRESHOLD,
        save=True,
        project=r"D:\Geek_Project\deployment\test_results",
        name="inference_test",
        exist_ok=True,
        verbose=False
    )

    # 4. 读取检测结果


    for result in results:

        if result.boxes is None or len(result.boxes) == 0:
            print("\n没有检测到水果")
            continue

        print("\n========== DETECTION RESULTS ==========")

        for index, box in enumerate(result.boxes):

            class_id = int(box.cls.item())
            confidence = float(box.conf.item())

            class_name = model.names[class_id]

            # 调用电控字段映射程序
            output = map_detection(class_id)

            xyxy = box.xyxy[0].tolist()

            print(f"\n目标 {index + 1}")
            print("类别 ID：", class_id)
            print("类别名称：", class_name)
            print("置信度：", round(confidence, 4))
            print("检测框：", [round(x, 2) for x in xyxy])

            print("DATA[3]：", output["DATA[3]"])
            print("DATA[4]：", output["DATA[4]"])
            print("DATA[5]：", output["DATA[5]"])

            print("预期出口：", output["expected_outlet"])
            print("状态：", output["status"])

    print("\n检测完成")
    print("标注图片保存目录：")
    print(r"D:\Geek_Project\deployment\test_results\inference_test")



# 5. 主程序


if __name__ == "__main__":

    model = load_model()

    # 自动读取测试集图片
    image_dir = Path(
        r"D:\Geek_Project\datasets\apple_orange_8\test\images"
    )

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

    images = sorted(
        p for p in image_dir.iterdir()
        if p.suffix.lower() in image_extensions
    )

    if not images:
        raise FileNotFoundError(
            f"测试集没有找到图片：{image_dir}"
        )

    # 自动选择第一张图片
    image_path = images[0]

    print("\n自动选择测试图片：", image_path)

    run_inference(model, image_path)