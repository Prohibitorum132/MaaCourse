import os
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from threading import Condition, Event
from time import monotonic
from typing import Callable


class CourseError(RuntimeError):
    pass


class Cancelled(CourseError):
    def __init__(self, message="已取消课程导航", *, app_closed=False, isolated=False):
        super().__init__(message)
        self.app_closed = app_closed
        self.isolated = isolated


class OperationTimedOut(RuntimeError):
    def __init__(self, deadline):
        self.deadline = deadline
        super().__init__("操作超时")


@dataclass(frozen=True)
class OperationDeadline:
    clock: Callable[[], float]
    expiry: float

    def remaining(self):
        seconds = self.expiry - self.clock()
        if seconds <= 0:
            raise OperationTimedOut(self)
        return seconds


_operation_deadline = ContextVar("operation_deadline", default=None)


@contextmanager
def operation_deadline(clock, seconds):
    deadline = OperationDeadline(clock, clock() + seconds)
    parent = _operation_deadline.get()
    token = _operation_deadline.set(parent if parent is not None and parent.remaining() <= seconds else deadline)
    try:
        yield deadline
    finally:
        _operation_deadline.reset(token)


def remaining_operation_time(limit=None):
    deadline = _operation_deadline.get()
    if deadline is None:
        return limit
    remaining = deadline.remaining()
    return remaining if limit is None else min(limit, remaining)


@dataclass(frozen=True)
class DeviceOperation:
    name: str
    started: float
    timeout: float


class LeaseBusy(RuntimeError):
    pass


@contextmanager
def exclusive_file(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise LeaseBusy(f"资源正在使用（{path.stem}）") from error
        yield


class TaskControl:
    def __init__(self):
        self.cancel = Event()
        self.condition = Condition()
        self.paused_at = None
        self.total_pause = 0.0
        self.revision = 0
        self.waiting_for_user = None
        self.user_action = None
        self.device_operation = None

    def pause(self):
        with self.condition:
            if self.paused_at is None and not self.cancel.is_set():
                self.paused_at = monotonic()
                self.revision += 1
                self.condition.notify_all()

    def resume(self):
        with self.condition:
            if self.paused_at is not None:
                self.total_pause += monotonic() - self.paused_at
                self.paused_at = None
                self.condition.notify_all()

    def stop(self):
        with self.condition:
            self.cancel.set()
            self.condition.notify_all()

    def time(self):
        with self.condition:
            return (self.paused_at if self.paused_at is not None else monotonic()) - self.total_pause

    def ready(self):
        with self.condition:
            while self.paused_at is not None and not self.cancel.is_set():
                self.condition.wait()
            return self.revision

    def post_if_ready(self, revision, post):
        # Order cancellation against the native enqueue, without locking its wait.
        with self.condition:
            if self.cancel.is_set() or self.paused_at is not None or self.revision != revision:
                return None
            return post()

    def wait(self, seconds):
        with self.condition:
            deadline = self.time() + seconds
            while not self.cancel.is_set():
                if self.paused_at is not None:
                    self.condition.wait()
                    continue
                remaining = deadline - self.time()
                if remaining <= 0:
                    return
                self.condition.wait(remaining)

    def wait_for_quiz(self, report_waiting):
        return self.wait_for_user("quiz", report_waiting)

    def finish_quiz(self, action="check"):
        self.finish_user("quiz", action)

    def wait_for_user(self, kind, report_waiting):
        with self.condition:
            while self.paused_at is not None and not self.cancel.is_set():
                self.condition.wait()
            if self.cancel.is_set():
                return
            self.waiting_for_user = kind
            self.user_action = None
            try:
                report_waiting()
                while self.waiting_for_user is not None and not self.cancel.is_set():
                    self.condition.wait(remaining_operation_time())
                return self.user_action
            finally:
                self.waiting_for_user = None

    def finish_user(self, kind, action):
        with self.condition:
            if self.waiting_for_user != kind or self.cancel.is_set():
                return
            self.user_action = action
            self.waiting_for_user = None
            self.condition.notify_all()
