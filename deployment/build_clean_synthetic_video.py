
from pathlib import Path
import cv2
import numpy as np
import json
import math
import random


# ============================================================
# 1. 基本配置
# ============================================================

ROOT = Path(r"D:\Geek_Project")

OUTPUT_DIR = (
    ROOT / "deployment" / "test_results" / "clean_synthetic_video"
)

VIDEO_PATH = OUTPUT_DIR / "clean_conveyor_test.mp4"
MANIFEST_PATH = OUTPUT_DIR / "clean_conveyor_manifest.json"

WIDTH = 960
HEIGHT = 540
FPS = 20
DURATION = 60

# 传送带在画面中的示意宽度
BELT_TOP = 190
BELT_BOTTOM = 350
BELT_WIDTH = BELT_BOTTOM - BELT_TOP

# 水果直径约为传送带宽度的 88.75%
FRUIT_SIZE = int(BELT_WIDTH * 3.55 / 4.0)

# 水果之间保持固定间距
FRUIT_SPACING = 230

# 水果移动速度（像素/帧）
SPEED = 4

SEED = 42
random.seed(SEED)


# ============================================================
# 2. 八种水果类别
# ============================================================

CLASSES = [
    "Apple_Overripe",
    "Apple_Ripe",
    "Apple_Rotten",
    "Apple_Unripe",
    "Orange_Overripe",
    "Orange_Ripe",
    "Orange_Rotten",
    "Orange_Unripe",
]


def get_fruit_type(class_name):
    if class_name.startswith("Apple"):
        return "APPLE"
    return "ORANGE"


# ============================================================
# 3. 绘制水果
# ============================================================

def draw_apple(img, cx, cy, size, quality):
    radius = size // 2

    # 苹果主体
    cv2.ellipse(
        img,
        (cx, cy),
        (radius, int(radius * 0.91)),
        0, 0, 360,
        (30, 80, 190),
        -1
    )

    # 苹果顶部凹陷和左右轮廓
    cv2.ellipse(
        img,
        (cx, cy - int(radius * 0.12)),
        (int(radius * 0.28), int(radius * 0.16)),
        0, 180, 360,
        (25, 65, 155),
        -1
    )

    # 叶片
    cv2.ellipse(
        img,
        (cx + 12, cy - radius + 9),
        (15, 6),
        -25, 0, 360,
        (45, 135, 55),
        -1
    )

    # 果柄
    cv2.line(
        img,
        (cx, cy - radius + 4),
        (cx + 2, cy - radius - 8),
        (50, 65, 75),
        4
    )

    # 高光
    cv2.ellipse(
        img,
        (cx - radius // 3, cy - radius // 3),
        (radius // 5, radius // 3),
        20, 0, 360,
        (95, 145, 225),
        -1
    )

    # 品质示意标记
    if quality == "BAD":
        cv2.circle(
            img,
            (cx + radius // 3, cy + radius // 4),
            max(5, radius // 8),
            (35, 35, 65),
            -1
        )


def draw_orange(img, cx, cy, size, quality):
    radius = size // 2

    cv2.circle(
        img,
        (cx, cy),
        radius,
        (20, 125, 235),
        -1
    )

    # 表面纹理
    for angle in range(0, 360, 30):
        x = cx + int(radius * 0.72 * math.cos(math.radians(angle)))
        y = cy + int(radius * 0.72 * math.sin(math.radians(angle)))

        cv2.circle(
            img,
            (x, y),
            3,
            (35, 155, 250),
            -1
        )

    # 叶片和果柄
    cv2.ellipse(
        img,
        (cx + 9, cy - radius + 7),
        (15, 6),
        -20, 0, 360,
        (45, 135, 55),
        -1
    )

    cv2.line(
        img,
        (cx, cy - radius + 5),
        (cx + 1, cy - radius - 5),
        (50, 65, 75),
        4
    )

    # 高光
    cv2.ellipse(
        img,
        (cx - radius // 3, cy - radius // 3),
        (radius // 5, radius // 4),
        20, 0, 360,
        (100, 185, 255),
        -1
    )

    if quality == "BAD":
        cv2.circle(
            img,
            (cx + radius // 3, cy + radius // 4),
            max(5, radius // 8),
            (20, 65, 125),
            -1
        )


def draw_fruit(img, cx, cy, size, class_name):
    fruit_type = get_fruit_type(class_name)

    quality = (
        "GOOD"
        if class_name.endswith("_Ripe")
        else "BAD"
    )

    if fruit_type == "APPLE":
        draw_apple(img, cx, cy, size, quality)
    else:
        draw_orange(img, cx, cy, size, quality)

    return {
        "fruit_type": fruit_type,
        "quality": quality,
        "class_name": class_name,
    }


# ============================================================
# 4. 绘制传送带
# ============================================================

def draw_conveyor(frame):
    # 背景
    frame[:] = (238, 238, 238)

    # 传送带主体
    cv2.rectangle(
        frame,
        (0, BELT_TOP),
        (WIDTH, BELT_BOTTOM),
        (65, 65, 65),
        -1
    )

    # 传送带边缘
    cv2.line(
        frame,
        (0, BELT_TOP),
        (WIDTH, BELT_TOP),
        (125, 125, 125),
        5
    )

    cv2.line(
        frame,
        (0, BELT_BOTTOM),
        (WIDTH, BELT_BOTTOM),
        (125, 125, 125),
        5
    )

    # 简单滚轮示意
    for x in range(30, WIDTH, 100):
        cv2.circle(
            frame,
            (x, BELT_TOP - 12),
            9,
            (90, 90, 90),
            -1
        )

        cv2.circle(
            frame,
            (x, BELT_BOTTOM + 12),
            9,
            (90, 90, 90),
            -1
        )

    cv2.putText(
        frame,
        "SINGLE-LANE CONVEYOR SIMULATION",
        (20, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (30, 30, 30),
        2
    )

    cv2.putText(
        frame,
        "Software motion test - NOT real camera footage",
        (20, 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (50, 50, 50),
        1
    )


# ============================================================
# 5. 生成水果序列
# ============================================================

def build_fruit_sequence():
    sequence = CLASSES * 2
    random.shuffle(sequence)

    result = []

    for index, class_name in enumerate(sequence):
        result.append({
            "sequence_index": index + 1,
            "class_name": class_name,
            "fruit_type": get_fruit_type(class_name),
            "quality": (
                "GOOD"
                if class_name.endswith("_Ripe")
                else "BAD"
            ),
        })

    return result


# ============================================================
# 6. 生成视频
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    sequence = build_fruit_sequence()

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(VIDEO_PATH),
        fourcc,
        FPS,
        (WIDTH, HEIGHT)
    )

    if not writer.isOpened():
        raise RuntimeError("无法创建 MP4 视频文件")

    total_frames = FPS * DURATION

    center_y = (BELT_TOP + BELT_BOTTOM) // 2

    for frame_index in range(total_frames):
        frame = np.zeros(
            (HEIGHT, WIDTH, 3),
            dtype=np.uint8
        )

        draw_conveyor(frame)

        # 每颗水果按固定间距排列
        for item in sequence:
            index = item["sequence_index"] - 1

            start_x = WIDTH + index * FRUIT_SPACING

            cx = int(
                start_x - frame_index * SPEED
            )

            # 水果完全离开画面后不再绘制
            if cx < -FRUIT_SIZE:
                continue

            if cx > WIDTH + FRUIT_SIZE:
                continue

            draw_fruit(
                frame,
                cx,
                center_y,
                FRUIT_SIZE,
                item["class_name"]
            )

            # 仅用于区分序列，不代表真实检测框
            cv2.putText(
                frame,
                f"F{index + 1:02d}",
                (cx - 18, center_y + FRUIT_SIZE // 2 + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1
            )

        cv2.putText(
            frame,
            f"Frame: {frame_index + 1}/{total_frames}",
            (20, 500),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (30, 30, 30),
            1
        )

        cv2.putText(
            frame,
            f"Fruit diameter ratio: 88.75% of belt width",
            (20, 525),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (30, 30, 30),
            1
        )

        writer.write(frame)

    writer.release()

    manifest = {
        "video": str(VIDEO_PATH),
        "width": WIDTH,
        "height": HEIGHT,
        "fps": FPS,
        "duration_seconds": DURATION,
        "total_frames": total_frames,
        "belt_width_pixels": BELT_WIDTH,
        "fruit_size_pixels": FRUIT_SIZE,
        "fruit_to_belt_ratio": round(
            FRUIT_SIZE / BELT_WIDTH,
            4
        ),
        "fruit_spacing_pixels": FRUIT_SPACING,
        "speed_pixels_per_frame": SPEED,
        "seed": SEED,
        "purpose": (
            "Software motion and queue-flow simulation only. "
            "Not a YOLO accuracy test or real hardware test."
        ),
        "sequence": sequence,
    }

    with open(
        MANIFEST_PATH,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            manifest,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("========== VIDEO BUILD COMPLETE ==========")
    print("Video:", VIDEO_PATH)
    print("Manifest:", MANIFEST_PATH)
    print("Resolution:", WIDTH, "x", HEIGHT)
    print("FPS:", FPS)
    print("Duration:", DURATION)
    print("Frames:", total_frames)
    print("Belt width:", BELT_WIDTH)
    print("Fruit size:", FRUIT_SIZE)
    print(
        "Fruit/belt ratio:",
        round(FRUIT_SIZE / BELT_WIDTH, 4)
    )
    print("Fruit count:", len(sequence))


if __name__ == "__main__":
    main()
