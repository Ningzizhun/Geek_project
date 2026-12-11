
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
import json


class FruitTaskManager:
    """
    水果分拣任务管理器。

    功能：
    1. 同一个 Track ID 只创建一次任务
    2. 无效识别不进入分拣队列
    3. 按任务创建顺序进入 FIFO 队列
    4. 支持查看和完成任务
    """

    def __init__(self):
        self.task_queue = deque()

        # 已经创建过任务的 Track ID
        self.seen_track_ids = set()

        # 保存所有创建过的任务
        self.tasks = []

        self.task_counter = 0

    def submit_detection(self, record):
        """
        接收 fruit_tracking.py 输出的单帧检测记录。

        返回：
            CREATED：成功创建任务
            DUPLICATE：重复 Track ID
            INVALID：不符合分拣条件
        """

        track_id = record.get("track_id")

        if track_id is None:
            return "INVALID"

        if not record.get("task_eligible", False):
            return "INVALID"

        if track_id in self.seen_track_ids:
            return "DUPLICATE"

        data5 = record.get("DATA[5]", 0)
        outlet = record.get("expected_outlet", 0)

        # 必须保证水果类别和品质均有效
        if data5 != 3 or outlet not in (1, 2, 3):
            return "INVALID"

        self.task_counter += 1

        task = {
            "task_id": self.task_counter,
            "track_id": track_id,
            "class_id": record.get("class_id"),
            "class_name": record.get("class_name"),
            "confidence": record.get("confidence"),
            "DATA[3]": record.get("DATA[3]"),
            "DATA[4]": record.get("DATA[4]"),
            "DATA[5]": data5,
            "expected_outlet": outlet,
            "frame_index": record.get("frame_index"),
            "created_at": datetime.now(
                timezone.utc
            ).isoformat(),
            "status": "PENDING"
        }

        self.seen_track_ids.add(track_id)
        self.tasks.append(task)
        self.task_queue.append(task)

        return "CREATED"

    def get_next_task(self):
        """查看队首任务，不移除。"""

        if not self.task_queue:
            return None

        return self.task_queue[0]

    def complete_next_task(self):
        """完成并移除队首任务。"""

        if not self.task_queue:
            return None

        task = self.task_queue.popleft()
        task["status"] = "COMPLETED"

        return task

    def get_queue_snapshot(self):
        """返回当前等待处理的任务。"""

        return list(self.task_queue)

    def export_json(self, output_path):
        """导出全部任务记录。"""

        output_path = Path(output_path)
        output_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            output_path,
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(
                self.tasks,
                f,
                ensure_ascii=False,
                indent=2
            )

        return output_path


def run_tests():

    manager = FruitTaskManager()

    apple = {
        "track_id": 1,
        "class_id": 1,
        "class_name": "Apple_Ripe",
        "confidence": 0.95,
        "DATA[3]": 0,
        "DATA[4]": 0,
        "DATA[5]": 3,
        "expected_outlet": 1,
        "frame_index": 1,
        "task_eligible": True
    }

    orange = {
        "track_id": 2,
        "class_id": 5,
        "class_name": "Orange_Ripe",
        "confidence": 0.91,
        "DATA[3]": 1,
        "DATA[4]": 0,
        "DATA[5]": 3,
        "expected_outlet": 2,
        "frame_index": 5,
        "task_eligible": True
    }

    invalid = {
        "track_id": 3,
        "DATA[3]": 0,
        "DATA[4]": 0,
        "DATA[5]": 0,
        "expected_outlet": 0,
        "task_eligible": False
    }

    print("========== TASK MANAGER TEST ==========")

    print("Apple:", manager.submit_detection(apple))

    # 模拟同一颗苹果连续出现在多个视频帧
    print("Apple again:", manager.submit_detection(apple))

    print("Orange:", manager.submit_detection(orange))

    print("Invalid:", manager.submit_detection(invalid))

    assert manager.submit_detection(apple) == "DUPLICATE"
    assert len(manager.get_queue_snapshot()) == 2

    print("\n========== FIFO ORDER TEST ==========")

    first = manager.get_next_task()

    print("First task:", first["class_name"])
    assert first["track_id"] == 1

    manager.complete_next_task()

    second = manager.get_next_task()

    print("Second task:", second["class_name"])
    assert second["track_id"] == 2

    manager.complete_next_task()

    assert manager.get_next_task() is None

    print("\n========== EXPORT TEST ==========")

    output = (
        Path(__file__).parent
        / "test_results"
        / "task_manager_test.json"
    )

    manager.export_json(output)

    print("Export:", output)
    print("\nALL TASK MANAGER TESTS PASSED")


if __name__ == "__main__":
    run_tests()
