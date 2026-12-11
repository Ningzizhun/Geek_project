from pathlib import Path
from collections import Counter
import json
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("deployment/test_results")
VIDEO = ROOT / "tracking/tracking_visualized.mp4"
BUNDLE = ROOT / "frontend_adapter/frontend_bundle.json"
OUT_DIR = Path("deployment/demo")
OUT = OUT_DIR / "果蔬视觉识别与分拣模块_核心演示_v2.mp4"

W, H, FPS = 1280, 720, 20
BG = (13, 25, 34)
PANEL = (25, 43, 53)
GREEN = (83, 215, 151)
WHITE = (240, 246, 246)
MUTED = (165, 184, 193)
ORANGE = (255, 181, 90)
BLUE = (105, 180, 240)

if not VIDEO.exists():
    raise FileNotFoundError(f"缺少跟踪视频：{VIDEO}")
if not BUNDLE.exists():
    raise FileNotFoundError(f"缺少数据文件：{BUNDLE}")
if OUT.exists():
    raise FileExistsError(f"新版视频已存在，不覆盖：{OUT}")

with open(BUNDLE, encoding="utf-8") as f:
    bundle = json.load(f)

detections = bundle["detection_events"]
tasks = bundle["sorting_task_events"]

def get_data(event):
    return event.get("data", event)

def get_object(event):
    return event.get("object", {})

det_rows = [e for e in detections if get_object(e)]
task_rows = [get_data(e) for e in tasks]

class_counts = Counter(
    get_object(e).get("class_name", "unknown") for e in det_rows
)
fruit_counts = Counter(
    get_object(e).get("fruit_type", "unknown") for e in det_rows
)
outlet_counts = Counter(
    get_data(e).get("expected_outlet") for e in tasks
)

font_path = Path("C:/Windows/Fonts/msyh.ttc")
if not font_path.exists():
    font_path = Path("C:/Windows/Fonts/simhei.ttf")
if not font_path.exists():
    raise RuntimeError("找不到微软雅黑或黑体字体")

font_cache = {}
def F(size):
    if size not in font_cache:
        font_cache[size] = ImageFont.truetype(str(font_path), size)
    return font_cache[size]

def text(draw, x, y, value, size=20, color=WHITE):
    draw.text((x, y), str(value), font=F(size), fill=color)

def base(title, subtitle=""):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    text(d, 34, 24, "果蔬视觉识别与分拣模块", 30, GREEN)
    text(d, 970, 34, "软件模拟演示", 17, ORANGE)
    d.line((30, 78, 1250, 78), fill=(65, 91, 102), width=2)
    text(d, 40, 100, title, 27, WHITE)
    if subtitle:
        text(d, 40, 143, subtitle, 16, MUTED)
    d.line((30, 665, 1250, 665), fill=(65, 91, 102), width=1)
    text(d, 32, 680,
         "软件模拟验证；非MaixCAM Pro实机画面；非真实机械分拣结果",
         15, MUTED)
    return img, d

def draw_apple(d, cx, cy, scale=1):
    r = int(34 * scale)
    d.ellipse((cx-r, cy-r, cx+r, cy+r), fill=(205, 65, 66))
    d.ellipse((cx-8*scale, cy-r-8*scale,
               cx+8*scale, cy-r+10*scale), fill=BG)
    d.line((cx, cy-r+4, cx+3*scale, cy-r-18*scale),
           fill=(110, 80, 45), width=max(2, int(4*scale)))
    d.ellipse((cx+2*scale, cy-r-22*scale,
               cx+27*scale, cy-r-10*scale), fill=GREEN)

def draw_orange(d, cx, cy, scale=1):
    r = int(33 * scale)
    d.ellipse((cx-r, cy-r, cx+r, cy+r), fill=(244, 151, 43))
    d.ellipse((cx-5*scale, cy-r-8*scale,
               cx+5*scale, cy-r+2*scale), fill=GREEN)
    d.line((cx, cy-r+2, cx+2*scale, cy-r-12*scale),
           fill=(110, 80, 45), width=max(2, int(3*scale)))

def draw_video_frame(canvas, frame):
    resized = cv2.resize(frame, (900, 506))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    canvas.paste(Image.fromarray(rgb), (30, 145))
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle((30, 145, 930, 651),
                        radius=8, outline=GREEN, width=2)
    return d

cap = cv2.VideoCapture(str(VIDEO))
if not cap.isOpened():
    raise RuntimeError("无法打开 tracking_visualized.mp4")

source_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
if source_frames < 1:
    raise RuntimeError("跟踪视频没有有效帧")

def read_source(index):
    index = max(0, min(index, source_frames - 1))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"无法读取源视频第{index}帧")
    return frame

def latest_track_records(frame_no, limit=4):
    latest = {}
    for e in det_rows:
        if int(e.get("frame_index", 0)) <= frame_no:
            obj = get_object(e)
            tid = obj.get("track_id")
            if tid is not None:
                latest[tid] = (int(e.get("frame_index", 0)), obj)
    return sorted(latest.values(), key=lambda x: x[0], reverse=True)[:limit]

def section_detection(out_frames):
    for n in range(out_frames):
        source_index = int(n * (source_frames - 1) / max(1, out_frames - 1))
        frame = read_source(source_index)
        img, d = base("目标检测与多目标跟踪",
                      "展示跟踪视频与检测事件记录；置信度来自实际数据")
        d = draw_video_frame(img, frame)

        text(d, 970, 160, "最近检测记录", 21, BLUE)
        frame_no = source_index + 1
        records = latest_track_records(frame_no, 4)

        if not records:
            text(d, 970, 220, "当前帧之前暂无检测记录", 15, MUTED)

        for i, (event_frame, obj) in enumerate(records):
            y = 210 + i * 94
            d.rounded_rectangle((960, y, 1240, y+80),
                                radius=10, fill=(38, 62, 70))
            text(d, 975, y+7,
                 f'ID {obj.get("track_id")}  {obj.get("class_name")}',
                 15, GREEN)
            text(d, 975, y+33,
                 f'置信度 {obj.get("confidence", 0):.4f}',
                 15, WHITE)
            text(d, 975, y+56,
                 f'检测帧 {event_frame}', 12, MUTED)

        text(d, 970, 600, "本批检测类别：Orange_Ripe", 14, ORANGE)
        text(d, 970, 625, "不代表苹果检测已通过", 13, MUTED)
        yield cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)

def section_rules(out_frames):
    for _ in range(out_frames):
        img, d = base("分拣规则配置示意",
                      "以下为预设出口映射规则，不代表本批次已实际识别出三类任务")

        cards = [
            (65, "1号出口", "成熟苹果", "规则：Apple_Ripe", "apple"),
            (455, "2号出口", "成熟橙子", "规则：Orange_Ripe", "orange"),
            (845, "3号出口", "缺陷果", "未成熟 / 过熟 / 腐烂", "bad")
        ]

        for x, outlet, title, detail, kind in cards:
            d.rounded_rectangle((x, 230, x+330, 500),
                                radius=18, fill=PANEL,
                                outline=(65, 91, 102), width=2)
            text(d, x+25, 255, outlet, 22, GREEN)
            if kind == "apple":
                draw_apple(d, x+165, 350, 1.15)
            elif kind == "orange":
                draw_orange(d, x+165, 350, 1.15)
            else:
                draw_apple(d, x+120, 350, 0.8)
                draw_orange(d, x+210, 350, 0.8)
            text(d, x+25, 420, title, 22, WHITE)
            text(d, x+25, 460, detail, 14, MUTED)

        d.rounded_rectangle((180, 535, 1100, 615),
                            radius=12, fill=(38, 62, 70))
        text(d, 215, 550,
             "规则定义：成熟苹果 → 1号   |   成熟橙子 → 2号   |   缺陷果 → 3号",
             17, GREEN)
        text(d, 250, 590,
             "本批次3380条检测记录全部为 Orange_Ripe，当前实际任务只覆盖2号出口",
             14, ORANGE)

        yield cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)

def section_fifo(out_frames):
    for _ in range(out_frames):
        img, d = base("FIFO分拣任务队列",
                      "以下为当前离线适配数据中的实际任务记录")
        text(d, 70, 205, f"任务总数：{len(task_rows)}", 25, GREEN)
        text(d, 420, 205, f"出口分布：{dict(outlet_counts)}", 20, WHITE)
        text(d, 800, 205, "队列顺序：task_id递增", 17, BLUE)

        for i, task in enumerate(task_rows[:5]):
            y = 275 + i * 67
            d.rounded_rectangle((75, y, 1205, y+54),
                                radius=9, fill=(38, 62, 70))
            text(d, 95, y+12,
                 f'任务 #{task.get("task_id")}', 17, GREEN)
            text(d, 300, y+12,
                 str(task.get("class_name")), 17, WHITE)
            text(d, 650, y+12,
                 f'品质：{task.get("quality_status")}', 16, WHITE)
            text(d, 880, y+12,
                 f'预期出口：{task.get("expected_outlet")}', 16, ORANGE)
            text(d, 1060, y+12,
                 f'状态：{task.get("status")}', 14, MUTED)

        text(d, 80, 630,
             "注意：预期出口是软件映射结果，不是物理出口执行反馈",
             16, MUTED)
        yield cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)

def section_json(out_frames):
    task = task_rows[0] if task_rows else {}
    sample = {
        "event": "sorting_task",
        "schema_version": "1.1",
        "data": {
            "task_id": task.get("task_id"),
            "track_id": task.get("track_id"),
            "class_name": task.get("class_name"),
            "confidence": task.get("confidence"),
            "DATA[3]": task.get("DATA[3]"),
            "DATA[4]": task.get("DATA[4]"),
            "DATA[5]": task.get("DATA[5]"),
            "expected_outlet": task.get("expected_outlet"),
            "status": task.get("status"),
            "weight": task.get("weight"),
            "actual_outlet": task.get("actual_outlet"),
            "sorting_success": task.get("sorting_success")
        }
    }
    lines = json.dumps(sample, ensure_ascii=False, indent=2).splitlines()

    for _ in range(out_frames):
        img, d = base("视觉数据封装与JSON输出",
                      "展示离线适配器生成的实际任务数据样例")
        d.rounded_rectangle((65, 190, 1215, 610),
                            radius=14, fill=(20, 35, 44),
                            outline=(65, 91, 102), width=2)
        for i, line in enumerate(lines[:18]):
            text(d, 95, 205+i*21, line, 15,
                 GREEN if '"' in line and ":" in line else WHITE)

        text(d, 70, 625,
             "重量：未连接  |  实际出口：未反馈  |  机械分拣成功：未报告",
             15, ORANGE)
        yield cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)

OUT_DIR.mkdir(parents=True, exist_ok=True)
writer = cv2.VideoWriter(
    str(OUT), cv2.VideoWriter_fourcc(*"mp4v"),
    FPS, (W, H)
)
if not writer.isOpened():
    cap.release()
    raise RuntimeError("MP4编码器初始化失败")

try:
    sections = [
        ("检测跟踪", section_detection(200), 200),
        ("出口规则", section_rules(140), 140),
        ("FIFO队列", section_fifo(120), 120),
        ("JSON输出", section_json(140), 140)
    ]
    written = 0
    for name, frames, count in sections:
        print(f"生成阶段：{name}")
        for frame in frames:
            writer.write(frame)
            written += 1
        print(f"累计帧数：{written}/{FPS*30}")
finally:
    writer.release()
    cap.release()

check = cv2.VideoCapture(str(OUT))
ok, first = check.read()
width = int(check.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(check.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = check.get(cv2.CAP_PROP_FPS)
frames = int(check.get(cv2.CAP_PROP_FRAME_COUNT))
check.release()

print("\nOUTPUT:", OUT.resolve())
print("SIZE MB:", round(OUT.stat().st_size / 1024 / 1024, 2))
print("RESOLUTION:", width, "x", height)
print("FPS:", fps)
print("FRAMES:", frames)
print("DURATION:", round(frames / fps, 2) if fps else None)
print("FIRST FRAME READABLE:", ok)
print("DETECTION EVENTS:", len(det_rows))
print("CLASS DISTRIBUTION:", dict(class_counts))
print("TASK COUNT:", len(task_rows))
print("OUTLET DISTRIBUTION:", dict(outlet_counts))
print("DONE")

