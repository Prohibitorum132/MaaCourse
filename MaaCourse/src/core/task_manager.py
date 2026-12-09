from maacourse.tasks import TaskManager as EngineTaskManager, TaskStore

from .scheduler import validate_schedule


class TaskManager:
    def __init__(self, settings, log, runtime):
        self.settings = settings
        self.log = log
        self.serial = None
        self.adb = None
        self.held = False
        self.device_busy = False
        self.last_task = None
        self.engine = EngineTaskManager(TaskStore(runtime / "tasks.sqlite3"), workers=1,
                                        eligible=self.eligible, finished=self.finished,
                                        options=lambda: settings.values)
        self.store = self.engine.store

    @property
    def active_id(self):
        return next(iter(self.engine.active), None)

    def tick(self, device_busy=False):
        self.device_busy = device_busy
        self.engine.tick()

    def eligible(self, task):
        return not self.held and not self.device_busy and task["serial"] == self.serial

    def bind(self, device):
        self.serial = device.address
        self.adb = device.adb_path
        self.last_task = None
        self.held = self.settings["held_serial"] == self.serial or self.recovery() is not None
        if self.pending():
            self.log.add("已载入此设备保存的任务计划", "队列")

    def interested(self):
        return self.active_id or self.last_task

    def pending(self):
        return self.store.pending(self.serial) if self.serial else []

    def recovery(self):
        return self.store.restore(self.serial) if self.serial and self.settings["restore"] else None

    def review(self):
        return self.store.review(self.serial) if self.serial and not self.active_id else None

    def resume_review(self, row):
        if self.store.requeue_review(row["id"], self.serial, self.adb):
            self.last_task = row["id"]
            self.set_held(False)
            self.log.add(f"已恢复任务「{row['course_name']}」", "队列")

    def restore(self, row):
        self.store.requeue_interrupted(row["id"], self.adb)
        self.set_held(False)
        self.log.add(f"已恢复「{row['course_name']}」到任务队列", "队列")

    def enqueue(self, entries, when=None):
        validate_schedule(when)
        ids = self.store.enqueue_many(entries, adb=self.adb, serial=self.serial, scheduled=when)
        if when is None:
            self.set_held(False)
            self.last_task = ids[0]
        self.log.add(f"已{'预约' if when else '加入'} {len(ids)} 项课程任务", "队列")

    def cancel_pending(self):
        for task in self.pending():
            self.engine.stop(task["id"])

    def finished(self, task, state, message):
        self.last_task = task["id"]
        if state in {"skipped", "completed_with_skips"}:
            self.log.add(f"「{task['course_name']}」{message}", "队列")
            return
        if state in {"failed", "needs_review"}:
            if state == "failed" and self.store.failure_category(task["id"]) in {
                "service_suspected", "local_network", "device_operation", "hard_stop",
            }:
                self.set_held(True)
            elif self.settings["on_error"] == "pause":
                self.set_held(True)
            elif self.settings["on_error"] == "stop":
                self.cancel_pending()

    def set_held(self, hold):
        self.held = hold
        try:
            if hold or self.settings["held_serial"] == self.serial:
                self.settings.update(held_serial=self.serial if hold else "")
        except OSError as error:
            self.log.add(f"无法保存队列暂停状态（{error}）", "异常")

    def close(self):
        self.engine.close(preserve_running=self.settings["restore"])
