
from pathlib import Path
import cv2
import random
import json
import math


ROOT = Path(r"D:\Geek_Project")

IMAGE_DIR = ROOT / "datasets" / "apple_orange_8" / "test" / "images"
LABEL_DIR = ROOT / "datasets" / "apple_orange_8" / "test" / "labels"

OUTPUT_DIR = ROOT / "deployment" / "test_results" / "synthetic_video"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_PATH = OUTPUT_DIR / "synthetic_conveyor_test.mp4"
MANIFEST_PATH = OUTPUT_DIR / "synthetic_conveyor_manifest.json"

CLASS_NAMES = {
    0: "Apple_Overripe",
    1: "Apple_Ripe",
    2: "Apple_Rotten",
    3: "Apple_Unripe",
    4: "Orange_Overripe",
    5: "Orange_Ripe",
    6: "Orange_Rotten",
    7: "Orange_Unripe",
}

OUTLETS = {
    0: 3,
    1: 1,
    2: 3,
    3: 3,
    4: 3,
    5: 2,
    6: 3,
    7: 3,
}

# 视频参数：仅为软件模拟参数，不代表实物测量值
WIDTH = 960
HEIGHT = 540
FPS = 20

BELT_X1 = 30
BELT_X2 = 930
BELT_Y1 = 180
BELT_Y2 = 370

FRUIT_SIZE = 165
FRUIT_GAP = 45

MOVE_SPEED = 6
PAUSE_FRAMES = 14
RECOGNITION_X = 480

RANDOM_SEED = 42


def collect_fruit_crops():

    candidates = {i: [] for i in range(8)}

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}

    for label_path in LABEL_DIR.glob("*.txt"):

        image_path = None

        for ext in image_extensions:
            candidate = IMAGE_DIR / (label_path.stem + ext)

            if candidate.exists():
                image_path = candidate
                break

        if image_path is None:
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            continue

        h, w = image.shape[:2]

        lines = label_path.read_text(
            encoding="utf-8"
        ).splitlines()

        for line in lines:

            parts = line.strip().split()

            if len(parts) < 5:
                continue

            try:
                class_id = int(float(parts[0]))

                if class_id not in candidates:
                    continue

                xc, yc, bw, bh = map(float, parts[1:5])

            except ValueError:
                continue

            x1 = int((xc - bw / 2) * w)
            y1 = int((yc - bh / 2) * h)
            x2 = int((xc + bw / 2) * w)
            y2 = int((yc + bh / 2) * h)

            margin_x = int((x2 - x1) * 0.08)
            margin_y = int((y2 - y1) * 0.08)

            x1 = max(0, x1 - margin_x)
            y1 = max(0, y1 - margin_y)
            x2 = min(w, x2 + margin_x)
            y2 = min(h, y2 + margin_y)

            crop = image[y1:y2, x1:x2]

            if crop.size == 0:
                continue

            candidates[class_id].append(crop)

    return candidates


def prepare_sprite(crop):

    h, w = crop.shape[:2]

    scale = min(
        FRUIT_SIZE / w,
        FRUIT_SIZE / h
    )

    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    resized = cv2.resize(
        crop,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    return resized


def make_fruit_sequence():

    rng = random.Random(RANDOM_SEED)

    candidates = collect_fruit_crops()

    sequence = []

    # 每种类别选择两颗，保证本轮覆盖全部8类
    for class_id in range(8):

        available = candidates[class_id]

        if len(available) < 2:
            raise RuntimeError(
                f"Class {class_id} has only "
                f"{len(available)} usable crops. "
                "At least 2 are required."
            )

        selected = rng.sample(available, 2)

        for crop in selected:

            sequence.append({
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
                "expected_outlet": OUTLETS[class_id],
                "sprite": prepare_sprite(crop)
            })

    rng.shuffle(sequence)

    return sequence


def draw_background(frame):

    frame[:] = (35, 35, 35)

    # 传送带主体
    cv2.rectangle(
        frame,
        (BELT_X1, BELT_Y1),
        (BELT_X2, BELT_Y2),
        (55, 105, 65),
        -1
    )

    # 传送带边缘
    cv2.rectangle(
        frame,
        (BELT_X1, BELT_Y1),
        (BELT_X2, BELT_Y2),
        (190, 190, 190),
        5
    )

    # 运行方向参考线
    center_y = (BELT_Y1 + BELT_Y2) // 2

    for x in range(BELT_X1 + 10, BELT_X2 - 10, 70):
        cv2.line(
            frame,
            (x, center_y + 88),
            (x + 25, center_y + 88),
            (120, 145, 125),
            2
        )

    cv2.putText(
        frame,
        "SINGLE-LANE CONVEYOR | SOFTWARE TEST",
        (35, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2
    )


def paste_sprite(frame, sprite, x, center_y):

    h, w = sprite.shape[:2]

    y = int(center_y - h / 2)
    x = int(x)

    frame_x1 = max(0, x)
    frame_y1 = max(0, y)

    frame_x2 = min(WIDTH, x + w)
    frame_y2 = min(HEIGHT, y + h)

    if frame_x1 >= frame_x2 or frame_y1 >= frame_y2:
        return

    sprite_x1 = frame_x1 - x
    sprite_y1 = frame_y1 - y

    sprite_x2 = sprite_x1 + (frame_x2 - frame_x1)
    sprite_y2 = sprite_y1 + (frame_y2 - frame_y1)

    frame[
        frame_y1:frame_y2,
        frame_x1:frame_x2
    ] = sprite[
        sprite_y1:sprite_y2,
        sprite_x1:sprite_x2
    ]


def main():

    sequence = make_fruit_sequence()

    print("========== VIDEO CONFIGURATION ==========")
    print("Fruit count:", len(sequence))
    print("FPS:", FPS)
    print("Resolution:", WIDTH, "x", HEIGHT)
    print("Fruit sequence:")

    manifest = []

    for index, item in enumerate(sequence, start=1):

        manifest.append({
            "sequence": index,
            "class_id": item["class_id"],
            "class_name": item["class_name"],
            "expected_outlet": item["expected_outlet"]
        })

        print(
            index,
            item["class_name"],
            "Outlet:",
            item["expected_outlet"]
        )

    writer = cv2.VideoWriter(
        str(VIDEO_PATH),
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS,
        (WIDTH, HEIGHT)
    )

    if not writer.isOpened():
        raise RuntimeError(
            "Cannot create MP4 video. Check OpenCV installation."
        )

    fruit_widths = [
        item["sprite"].shape[1]
        for item in sequence
    ]

    max_fruit_width = max(fruit_widths)

    spacing = max_fruit_width + FRUIT_GAP

    center_y = (BELT_Y1 + BELT_Y2) // 2

    travel = 0
    pause_remaining = 0
    next_event = 0

    max_travel = (
        (len(sequence) - 1) * spacing
        + WIDTH
        + max_fruit_width
        + 250
    )

    frame_count = 0

    print("\n========== GENERATING VIDEO ==========")

    while travel <= max_travel:

        positions = [
            -max_fruit_width - i * spacing + travel
            for i in range(len(sequence))
        ]

        paused_now = False
        event_text = "CONVEYOR: RUNNING"

        # 每颗水果经过虚拟识别坐标时暂停
        # 该坐标只用于软件模拟，不代表摄像头实际位置
        if pause_remaining > 0:

            pause_remaining -= 1
            paused_now = True
            event_text = "VISION: DETECTED | MOTOR: STOP"

        elif next_event < len(sequence):

            current_x = positions[next_event]
            current_center = (
                current_x
                + sequence[next_event]["sprite"].shape[1] / 2
            )

            if current_center >= RECOGNITION_X:

                item = sequence[next_event]

                event_text = (
                    f"VISION: {item['class_name']} | "
                    f"OUTLET: {item['expected_outlet']} | "
                    "MOTOR: STOP"
                )

                pause_remaining = PAUSE_FRAMES
                next_event += 1
                paused_now = True

        frame = (
            cv2.UMat(HEIGHT, WIDTH, cv2.CV_8UC3).get()
        )

        draw_background(frame)

        for i, item in enumerate(sequence):

            paste_sprite(
                frame,
                item["sprite"],
                positions[i],
                center_y
            )

        cv2.putText(
            frame,
            event_text[:95],
            (35, 475),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 230, 100),
            2
        )

        cv2.putText(
            frame,
            "F103: RESULT / STATE EVENT SIMULATION",
            (35, 510),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (220, 220, 220),
            1
        )

        writer.write(frame)

        frame_count += 1

        if not paused_now:
            travel += MOVE_SPEED

    writer.release()

    with open(
        MANIFEST_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            manifest,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n========== GENERATION COMPLETE ==========")
    print("Frames:", frame_count)
    print("Video:", VIDEO_PATH)
    print("Manifest:", MANIFEST_PATH)
    print("ALL VIDEO GENERATION STEPS COMPLETED")


if __name__ == "__main__":
    main()
