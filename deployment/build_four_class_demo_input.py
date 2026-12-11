from pathlib import Path
import cv2
import random
import json

ROOT = Path(r"D:\Geek_Project")
IMAGE_DIR = ROOT / "datasets" / "apple_orange_8" / "test" / "images"
LABEL_DIR = ROOT / "datasets" / "apple_orange_8" / "test" / "labels"

OUTPUT_DIR = ROOT / "deployment" / "demo" / "four_class_tracking"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VIDEO_PATH = OUTPUT_DIR / "four_class_input.mp4"
MANIFEST_PATH = OUTPUT_DIR / "four_class_input_manifest.json"

CLASSES = {
    1: "Apple_Ripe",
    3: "Apple_Unripe",
    5: "Orange_Ripe",
    7: "Orange_Unripe",
}

WIDTH = 960
HEIGHT = 540
FPS = 20

BELT_X1 = 30
BELT_X2 = 930
BELT_Y1 = 180
BELT_Y2 = 370

FRUIT_SIZE = 150
FRUIT_GAP = 60
MOVE_SPEED = 5

SAMPLES_PER_CLASS = 4
RANDOM_SEED = 2026


def collect_candidates():
    candidates = {cid: [] for cid in CLASSES}
    extensions = [".jpg", ".jpeg", ".png", ".bmp"]

    for label_path in LABEL_DIR.glob("*.txt"):
        image_path = next(
            (
                IMAGE_DIR / (label_path.stem + ext)
                for ext in extensions
                if (IMAGE_DIR / (label_path.stem + ext)).exists()
            ),
            None
        )

        if image_path is None:
            continue

        image = cv2.imread(str(image_path))
        if image is None:
            continue

        h, w = image.shape[:2]
        used_classes = set()

        for line in label_path.read_text(
            encoding="utf-8"
        ).splitlines():

            parts = line.strip().split()
            if len(parts) < 5:
                continue

            try:
                cid = int(float(parts[0]))
                if cid not in CLASSES or cid in used_classes:
                    continue

                xc, yc, bw, bh = map(float, parts[1:5])
            except ValueError:
                continue

            x1 = int((xc - bw / 2) * w)
            y1 = int((yc - bh / 2) * h)
            x2 = int((xc + bw / 2) * w)
            y2 = int((yc + bh / 2) * h)

            mx = max(2, int((x2 - x1) * 0.08))
            my = max(2, int((y2 - y1) * 0.08))

            x1 = max(0, x1 - mx)
            y1 = max(0, y1 - my)
            x2 = min(w, x2 + mx)
            y2 = min(h, y2 + my)

            crop = image[y1:y2, x1:x2]

            if crop.size == 0:
                continue

            candidates[cid].append({
                "image": image_path.name,
                "crop": crop.copy()
            })

            used_classes.add(cid)

    return candidates


def prepare_sprite(crop):
    h, w = crop.shape[:2]

    scale = min(FRUIT_SIZE / w, FRUIT_SIZE / h)

    nw = max(1, int(w * scale))
    nh = max(1, int(h * scale))

    return cv2.resize(
        crop,
        (nw, nh),
        interpolation=cv2.INTER_AREA
    )


def draw_background(frame):
    frame[:] = (35, 35, 35)

    cv2.rectangle(
        frame,
        (BELT_X1, BELT_Y1),
        (BELT_X2, BELT_Y2),
        (55, 105, 65),
        -1
    )

    cv2.rectangle(
        frame,
        (BELT_X1, BELT_Y1),
        (BELT_X2, BELT_Y2),
        (190, 190, 190),
        5
    )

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

    fx1 = max(0, x)
    fy1 = max(0, y)
    fx2 = min(WIDTH, x + w)
    fy2 = min(HEIGHT, y + h)

    if fx1 >= fx2 or fy1 >= fy2:
        return

    sx1 = fx1 - x
    sy1 = fy1 - y
    sx2 = sx1 + fx2 - fx1
    sy2 = sy1 + fy2 - fy1

    frame[fy1:fy2, fx1:fx2] = sprite[sy1:sy2, sx1:sx2]


def main():
    rng = random.Random(RANDOM_SEED)
    candidates = collect_candidates()

    sequence = []

    print("========== FOUR-CLASS INPUT ==========")

    for cid, name in CLASSES.items():
        available = candidates[cid]

        print(name, "available:", len(available))

        if len(available) < SAMPLES_PER_CLASS:
            raise RuntimeError(
                f"{name}: only {len(available)} usable images"
            )

        selected = rng.sample(available, SAMPLES_PER_CLASS)

        for item in selected:
            sequence.append({
                "class_id": cid,
                "class_name": name,
                "source_image": item["image"],
                "sprite": prepare_sprite(item["crop"])
            })

    rng.shuffle(sequence)

    manifest = []
    for index, item in enumerate(sequence, start=1):
        manifest.append({
            "sequence": index,
            "class_id": item["class_id"],
            "class_name": item["class_name"],
            "source_image": item["source_image"]
        })

    max_width = max(item["sprite"].shape[1] for item in sequence)
    spacing = max_width + FRUIT_GAP
    center_y = (BELT_Y1 + BELT_Y2) // 2

    max_travel = (
        (len(sequence) - 1) * spacing
        + WIDTH
        + max_width
        + 100
    )

    writer = cv2.VideoWriter(
        str(VIDEO_PATH),
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS,
        (WIDTH, HEIGHT)
    )

    if not writer.isOpened():
        raise RuntimeError("Cannot create input video")

    frame_count = 0

    print("Fruit targets:", len(sequence))
    print("Generating video...")

    try:
        travel = 0

        while travel <= max_travel:
            frame = cv2.UMat(
                HEIGHT, WIDTH, cv2.CV_8UC3
            ).get()

            draw_background(frame)

            for i, item in enumerate(sequence):
                x = -max_width - i * spacing + travel

                paste_sprite(
                    frame,
                    item["sprite"],
                    x,
                    center_y
                )

            writer.write(frame)
            frame_count += 1
            travel += MOVE_SPEED

    finally:
        writer.release()

    output_manifest = {
        "video": str(VIDEO_PATH),
        "width": WIDTH,
        "height": HEIGHT,
        "fps": FPS,
        "frames": frame_count,
        "duration_seconds": round(frame_count / FPS, 2),
        "targets": manifest,
        "purpose": (
            "Software demonstration input using crops from "
            "annotated test images. Detection and tracking must "
            "be performed by the actual YOLO and ByteTrack pipeline."
        )
    }

    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(output_manifest, f, ensure_ascii=False, indent=2)

    print("========== COMPLETE ==========")
    print("Frames:", frame_count)
    print("Duration:", round(frame_count / FPS, 2), "seconds")
    print("Video:", VIDEO_PATH)
    print("Manifest:", MANIFEST_PATH)


if __name__ == "__main__":
    main()
