import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from io import BytesIO
from pathlib import Path
from sqlite3 import Error as DatabaseError, Row, connect
from threading import Lock
from time import monotonic, time
from uuid import uuid4

import numpy as np
from PIL import Image

from .adapters import get_adapter
from .ai import AISettings
from .control import LeaseBusy, OperationTimedOut, TaskControl, exclusive_file
from .course import DEFAULT_COURSE, require_automation, resolve_chapter_scope
from .device import AdbDisconnected, CourseError, MaaDevice, RUNTIME
from .environment import EnvironmentReport, inspect_environment
from .layouts import FLOW
from .navigation import Cancelled, HardStop
from .pipeline_schema import load_pipeline_file
from .progress import ProgressHistory, ReviewRequired
from .question_bank import QuestionBankResolver
from .quiz import (QuizOverlapUnknown, QuizProgress, QuizReviewRequired, answer_quiz, check_quiz_completion,
                   question_pixels, quiz_status, same_quiz, save_quiz_draft, submit_quiz)
from .scan_recorder import ScanRecorder
from .session import LearningSession


STATES = {
    "queued": "等待", "running": "运行", "paused": "暂停", "awaiting_quiz": "待提交", "quiz_retry": "待重试",
    "stopping": "正在停止", "awaiting_pipeline": "待流程确认", "pipeline": "流程",
    "stopped": "已停止", "completed": "已结束", "completed_with_skips": "部分跳过完成",
    "skipped": "已跳过", "needs_review": "待核对",
    "failed": "失败", "interrupted": "上次退出时中断",
}
QUIZ_WAIT_STATES = {"awaiting_quiz", "quiz_retry"}


class TaskStore:
    def __init__(self, path=RUNTIME / "tasks.sqlite3"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connection()) as db, db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS tasks (
                    id TEXT PRIMARY KEY, adb TEXT, serial TEXT NOT NULL, course_path TEXT NOT NULL,
                    course_name TEXT NOT NULL, chapter TEXT, mode TEXT NOT NULL,
                    scheduled REAL NOT NULL, created REAL NOT NULL,
                    state TEXT NOT NULL, detail TEXT NOT NULL,
                    started REAL, finished REAL, environment TEXT, skip_reason TEXT
                );
                CREATE TABLE IF NOT EXISTS task_events (
                    id INTEGER PRIMARY KEY, task_id TEXT NOT NULL, at REAL NOT NULL,
                    kind TEXT NOT NULL, detail TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS task_due ON tasks(state, scheduled, created);
                CREATE INDEX IF NOT EXISTS task_event_lookup ON task_events(task_id, id);
                CREATE TABLE IF NOT EXISTS quiz_references (
                    task_id TEXT NOT NULL, chapter TEXT NOT NULL, quiz_key TEXT NOT NULL, number INTEGER NOT NULL,
                    image BLOB NOT NULL, answer TEXT, explanation TEXT, issue TEXT,
                    PRIMARY KEY (task_id, chapter, quiz_key, number)
                );
            """)
            columns = {row[1] for row in db.execute("PRAGMA table_info(tasks)")}
            if "environment" not in columns:
                db.execute("ALTER TABLE tasks ADD COLUMN environment TEXT")
            if "skip_reason" not in columns:
                db.execute("ALTER TABLE tasks ADD COLUMN skip_reason TEXT")

    def save_quiz_reference(self, task_id, chapter, quiz_key, question, result, issue):
        pixels = question_pixels(question)
        if pixels is not None and getattr(pixels, "size", 0):
            encoded = BytesIO()
            picture = Image.fromarray(np.ascontiguousarray(pixels[:, :, ::-1]))
            picture.thumbnail((1080, 2200))
            picture.save(encoded, format="PNG")
            image_bytes = encoded.getvalue()
        else:
            image_bytes = b""
        answer = "、".join(result.answer) if result is not None else None
        explanation = result.explanation if result is not None else None
        with closing(self.connection()) as db, db:
            db.execute("""
                INSERT INTO quiz_references VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id, chapter, quiz_key, number) DO UPDATE SET
                    image=CASE WHEN length(excluded.image) > 0 THEN excluded.image ELSE quiz_references.image END,
                    answer=COALESCE(excluded.answer, quiz_references.answer),
                    explanation=COALESCE(excluded.explanation, quiz_references.explanation), issue=excluded.issue
            """, (task_id, chapter, quiz_key, question.number, image_bytes, answer, explanation, issue))

    def quiz_references(self, task_id):
        with closing(self.connection()) as db:
            return db.execute("""
                SELECT chapter, quiz_key, number, answer, explanation, issue
                FROM quiz_references WHERE task_id=? ORDER BY chapter, quiz_key, number
            """, (task_id,)).fetchall()

    def quiz_reference_image(self, task_id, chapter, quiz_key, number):
        with closing(self.connection()) as db:
            row = db.execute("""
                SELECT image FROM quiz_references WHERE task_id=? AND chapter=? AND quiz_key=? AND number=?
            """, (task_id, chapter, quiz_key, number)).fetchone()
            return row["image"] if row else b""

    def connection(self):
        db = connect(self.path, timeout=5)
        db.execute("PRAGMA busy_timeout = 5000")
        db.row_factory = Row
        return db

    def enqueue(self, *, adb, serial, course_path=None, chapter=None, mode="watch", scheduled=None):
        return self.enqueue_many([(course_path, chapter, mode)], adb=adb, serial=serial, scheduled=scheduled)[0]

    def enqueue_many(self, entries, *, adb, serial, scheduled=None):
        now = time()
        rows = [self.prepare_entry(adb, serial, *entry, scheduled, now, runtime=self.path.parent) for entry in entries]
        with closing(self.connection()) as db, db:
            db.executemany("""INSERT INTO tasks
                           (id, adb, serial, course_path, course_name, chapter, mode, scheduled, created, state, detail)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'queued', ?)""", rows)
            for task_id, *_, message in rows:
                self.add_event(db, task_id, "queued", message)
        return [row[0] for row in rows]

    @staticmethod
    def prepare_entry(adb, serial, course_path, chapter, mode, scheduled, now, *, runtime=RUNTIME):
        if not serial or mode not in {"open", "watch", "resume", "monitor"}:
            raise CourseError("请选择设备和任务类型")
        course_path = Path(course_path or DEFAULT_COURSE).resolve()
        course = require_automation(get_adapter(course_path).load_course(course_path, runtime=runtime), runtime=runtime)
        if mode in {"watch", "resume"}:
            full_course = course.get("entry_pipeline_full_course") is True
            if full_course:
                if not course.get("entry_pipeline"):
                    raise CourseError("请先为整门课程绑定一个自定义流程")
                if chapter:
                    raise CourseError("该课程使用整门课流程，请取消指定章节后加入队列")
            bindings = ("entry_pipeline",) if full_course else ("entry_pipeline", "pipeline")
            for key in bindings:
                if pipeline_id := course.get(key):
                    try:
                        load_pipeline_file(runtime, pipeline_id, check_images=False)
                    except (ValueError, OSError) as error:
                        raise CourseError(f"课程「{course['name']}」的绑定流程无法加载（{error}）") from error
        scope = resolve_chapter_scope(course)
        if chapter and scope is not None and chapter not in scope:
            raise CourseError(f"章节 {chapter} 不在当前课程的启用列表中")
        if adb:
            adb = str(Path(adb).resolve())
        return (uuid4().hex, adb, serial, str(course_path), course["name"], chapter, mode,
                scheduled if scheduled is not None else now, now, "等待执行")

    @staticmethod
    def add_event(db, task_id, kind, text):
        db.execute("INSERT INTO task_events(task_id, at, kind, detail) VALUES (?, ?, ?, ?)",
                   (task_id, time(), kind, text))

    def update(self, task_id, state, text, *, failure=None, expected=None, skip_reason=None):
        now = time()
        with closing(self.connection()) as db, db:
            changed = db.execute("""UPDATE tasks SET state=?, detail=?,
                         skip_reason=CASE WHEN ? IS NOT NULL THEN ? ELSE skip_reason END,
                         started=CASE WHEN ?='running' THEN coalesce(started, ?) ELSE started END,
                         finished=CASE WHEN ? IN ('stopped','completed','completed_with_skips','skipped','needs_review','failed','interrupted')
                                       THEN ? ELSE NULL END WHERE id=? AND (? IS NULL OR state=?)""",
                                 (state, text, skip_reason, skip_reason, state, now, state, now, task_id, expected, expected)).rowcount
            if not changed:
                return
            if failure:
                self.add_event(db, task_id, "failure_evidence", json.dumps(failure, ensure_ascii=False))
            self.add_event(db, task_id, state, text)

    def add_diagnostic(self, task_id, kind, detail):
        with closing(self.connection()) as db, db:
            self.add_event(db, task_id, kind, detail)

    def save_environment(self, task_id, report):
        if report is None:
            return
        if isinstance(report, EnvironmentReport):
            payload = json.dumps(report.to_json(), ensure_ascii=False)
        elif isinstance(report, dict):
            payload = json.dumps(report, ensure_ascii=False)
        else:
            payload = str(report)
        with closing(self.connection()) as db, db:
            db.execute("UPDATE tasks SET environment=? WHERE id=?", (payload, task_id))

    def failure_category(self, task_id):
        with closing(self.connection()) as db:
            row = db.execute("""
                SELECT detail FROM task_events WHERE task_id=? AND kind='failure_evidence'
                AND id > coalesce((SELECT max(id) FROM task_events WHERE task_id=? AND kind='queued'), 0)
                ORDER BY id DESC LIMIT 1
            """, (task_id, task_id)).fetchone()
        return json.loads(row["detail"])["category"] if row else None

    def report(self, task_id, text, *, kind="navigation"):
        with closing(self.connection()) as db, db:
            db.execute("UPDATE tasks SET detail=? WHERE id=? AND state='running'", (text, task_id))
            self.add_event(db, task_id, kind, text)

    def interrupted(self):
        with closing(self.connection()) as db:
            rows = db.execute("""SELECT id FROM tasks
                              WHERE state IN ('running', 'paused', 'awaiting_quiz', 'quiz_retry',
                                              'awaiting_pipeline', 'stopping')""").fetchall()
        for row in rows:
            self.update(row["id"], "interrupted", "上次程序退出时任务未结束，请重新加入队列")

    def due(self, now):
        with closing(self.connection()) as db:
            return db.execute("SELECT * FROM tasks WHERE state='queued' AND scheduled<=? ORDER BY scheduled, created, rowid",
                              (now,)).fetchall()

    def pending(self, serial):
        with closing(self.connection()) as db:
            return db.execute("""SELECT * FROM tasks WHERE serial=? AND state='queued'
                                 ORDER BY scheduled, created, rowid""", (serial,)).fetchall()

    def active_course_paths(self):
        with closing(self.connection()) as db:
            return {row[0] for row in db.execute("""SELECT DISTINCT course_path FROM tasks
                       WHERE state IN ('queued', 'running', 'paused', 'awaiting_quiz', 'quiz_retry',
                                       'awaiting_pipeline', 'stopping')""")}

    def restore(self, serial):
        with closing(self.connection()) as db:
            return db.execute("""SELECT * FROM tasks WHERE serial=? AND state='interrupted'
                                 ORDER BY created DESC, rowid DESC LIMIT 1""", (serial,)).fetchone()

    def requeue_interrupted(self, task_id, adb):
        message = "等待恢复，开始前重新识别当前页面"
        with closing(self.connection()) as db, db:
            changed = db.execute("""UPDATE tasks SET state='queued', detail=?, adb=?, mode=CASE
                                    WHEN mode='watch' THEN 'resume' ELSE mode END, started=NULL, finished=NULL
                                    WHERE id=? AND state='interrupted'""", (message, adb, task_id)).rowcount
            if changed:
                self.add_event(db, task_id, "queued", message)

    def review(self, serial):
        with closing(self.connection()) as db:
            latest = db.execute("""SELECT * FROM tasks WHERE serial=? AND started IS NOT NULL AND finished IS NOT NULL
                                   ORDER BY finished DESC, rowid DESC LIMIT 1""", (serial,)).fetchone()
            return latest if latest and latest["state"] in {"failed", "needs_review"} else None

    def requeue_review(self, task_id, serial, adb):
        message = "等待人工恢复，将重新识别原章节"
        with closing(self.connection()) as db, db:
            changed = db.execute("""UPDATE tasks SET state='queued', detail=?, adb=?, mode=CASE
                                    WHEN mode IN ('watch', 'resume') OR state='needs_review' AND mode='monitor'
                                    THEN 'resume' ELSE mode END, started=NULL, finished=NULL
                                    WHERE id=? AND serial=? AND state IN ('failed', 'needs_review')""",
                                 (message, adb, task_id, serial)).rowcount
            if changed:
                self.add_event(db, task_id, "queued", message)
            return bool(changed)

    def recent(self):
        with closing(self.connection()) as db:
            return db.execute("SELECT * FROM tasks ORDER BY created DESC LIMIT 200").fetchall()

    def get(self, task_id):
        with closing(self.connection()) as db:
            return db.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()

    def events(self, task_id, *, after_id=0):
        with closing(self.connection()) as db:
            return list(reversed(db.execute("""SELECT id, at, kind, detail FROM task_events WHERE task_id=? AND id>?
                                                ORDER BY id DESC LIMIT 150""", (task_id, after_id)).fetchall()))

    def snapshots(self, task_id):
        with closing(self.connection()) as db:
            return db.execute("SELECT detail FROM task_events WHERE task_id=? AND kind='snapshot' ORDER BY id DESC",
                              (task_id,)).fetchall()

    def protected_snapshots(self):
        with closing(self.connection()) as db:
            return {row[0] for row in db.execute("""
                SELECT e.detail FROM task_events e JOIN tasks t ON t.id=e.task_id
                WHERE e.kind='snapshot' AND t.state NOT IN (
                    'completed', 'completed_with_skips', 'skipped', 'stopped', 'failed'
                )
            """)}

    def prune_diagnostics(self, before):
        terminal = "('completed', 'completed_with_skips', 'skipped', 'stopped', 'failed')"
        with closing(self.connection()) as db, db:
            db.execute(f"""
                DELETE FROM task_events WHERE at < ? AND kind IN ('navigation', 'recovery', 'quiz_vision', 'pipeline')
                AND task_id IN (SELECT id FROM tasks WHERE state IN {terminal})
            """, (before,))
            db.execute(f"""
                DELETE FROM quiz_references
                WHERE task_id IN (SELECT id FROM tasks WHERE finished IS NOT NULL AND finished < ? AND state IN {terminal})
            """, (before,))


class TaskManager:
    def __init__(self, store=None, *, workers=4, runner=None, eligible=None, finished=None, options=None):
        self.store = store if store is not None else TaskStore()
        self.worker_count = workers
        self.runner = self.run_task if runner is None else runner
        self.eligible = eligible
        self.finished = finished
        self.options = options
        self.active = {}
        self.paused = set()
        self.retry_at = {}
        self.previews = {}
        self.preview_lock = Lock()
        self.closing = False
        self.preserve_running = False
        self.closed = False
        self.lease = exclusive_file(self.store.path.with_suffix(".lock"))
        self.lease.__enter__()
        try:
            self.store.interrupted()
            self.executor = ThreadPoolExecutor(max_workers=workers)
        except BaseException:
            self.lease.__exit__(None, None, None)
            raise

    def run_task(self, task, control):
        if control.cancel.is_set():
            raise Cancelled()
        adapter = get_adapter(task["course_path"])
        runtime = self.store.path.parent
        require_automation(adapter.load_course(task["course_path"], runtime=runtime), runtime=runtime)
        options = dict(self.options()) if self.options else {}
        device = MaaDevice.connect(task["adb"], task["serial"], resources=adapter.resources, control=control)
        if control.cancel.is_set():
            device.close()
            raise Cancelled()
        device.auto_reconnect = options.get("reconnect", True)
        task_id = task["id"]

        def preview(frame):
            with self.preview_lock:
                self.previews[task_id] = frame

        with closing(device), device.control_session():
            env_report = None
            if isinstance(device, MaaDevice):
                env_report = inspect_environment(device)
                self.store.save_environment(task_id, env_report)
                if env_report.level() == "block":
                    raise CourseError(f"环境自检未通过：{env_report.blocking_summary()}")
            elif options.get("environment"):
                env_report = options["environment"]
                self.store.save_environment(task_id, env_report)
            nav = adapter.navigation(device, course_path=task["course_path"], control=control, runtime=runtime,
                                     report=lambda text: self.store.report(task_id, text), preview=preview,
                                     diagnostics=lambda text: self.store.add_diagnostic(task_id, "recovery", text))
            nav.environment_report = env_report
            nav.recorder = ScanRecorder(options.get("scan_recording", "on_failure"), runtime / "recordings")
            history = ProgressHistory(self.store.path.parent / "learning.sqlite3")
            nav.progress_history = history
            nav.run_id = task_id
            nav.debug_quiz = options.get("log_level") == "debug"
            nav.quiz_diagnostic = lambda detail: self.store.add_diagnostic(task_id, "quiz_vision", detail)
            nav.content_evidence = lambda frame: self.save_evidence_frame(task_id, frame)
            try:
                activity = nav.foreground_activity()
                in_player = bool(activity and activity.endswith(nav.player_activity))
                full_pipeline = nav.course.get("entry_pipeline_full_course") is True and bool(nav.course.get("entry_pipeline"))
                if in_player and task["mode"] not in {"resume", "monitor"} and not (full_pipeline and task["mode"] == "watch"):
                    raise CourseError("模拟器中已有打开的视频，请返回课程列表后重新入队")
                if not in_player and task["mode"] == "monitor":
                    raise CourseError("学习通当前没有打开播放器，请在模拟器中先打开视频")
                if task["mode"] in {"watch", "resume", "monitor"}:
                    session = LearningSession(nav, history, run_id=task_id,
                                              playback_logs=options.get("log_level") != "brief",
                                              allow_skip_continue=options.get("on_error") == "continue",
                                              chapter_review=lambda chapter, **target: self.review_quiz(
                                                  nav, control, task_id, chapter, **target),
                                              pipeline_quiz=lambda step, selection: self.run_pipeline_quiz(
                                                  nav, control, task_id, step, selection),
                                              pipeline_confirm=lambda message: self.wait_for_pipeline_confirmation(
                                                  nav, control, task_id, message),
                                              pipeline_report=lambda message: self.store.report(
                                                  task_id, message, kind="pipeline"))
                    result = session.run(task["chapter"], resume=task["mode"] == "resume",
                                         monitor_only=task["mode"] == "monitor")
                    if result in {"needs_review", "skipped"} or (
                        result == "completed_with_skips" and nav.failure_frame is not None
                    ):
                        self.save_failure_frame(task_id, nav)
                    if result in {"skipped", "completed_with_skips"}:
                        return result, session.result_detail or session.skip_reason or "", session.skip_reason
                    if result == "completed" and session.result_detail:
                        return result, session.result_detail
                    return result
                nav.open_next_video(task["chapter"])
                return "completed"
            except Cancelled:
                raise
            except HardStop as error:
                nav.check_cancelled()
                self.save_failure_frame(task_id, nav, error)
                raise
            except ReviewRequired as error:
                nav.check_cancelled()
                history.add(task_id, device.address, nav.course["name"], nav.active_chapter,
                            error.history_state, str(error))
                nav.report(str(error))
                self.save_failure_frame(task_id, nav)
                return "needs_review"
            except (CourseError, OSError) as error:
                nav.check_cancelled()
                self.save_failure_frame(task_id, nav, error)
                raise

    def _make_question_bank(self, options, *, use_local=None, use_ocs=None):
        store_path = getattr(getattr(self, "store", None), "path", None)
        if not isinstance(store_path, Path):
            return None
        opts = options or {}
        local_on = bool(opts.get("question_bank_enabled", False) if use_local is None else use_local)
        ocs_on = bool(opts.get("ocs_bank_enabled", False) if use_ocs is None else use_ocs)
        if not local_on and not ocs_on:
            return None
        return QuestionBankResolver(store_path.parent, use_local=local_on, use_ocs=ocs_on)

    def review_quiz(self, nav, control, task_id, chapter, *, reference=None, quiz_key=None, options_override=None):
        course = getattr(nav, "course", None)
        selected = isinstance(course, dict) and "enabled_content" in course
        opts = self.options() if self.options else {}
        if options_override:
            opts = {**opts, **options_override}
        has_solver = bool(
            opts.get("ai_enabled", False)
            or opts.get("question_bank_enabled", False)
            or opts.get("ocs_bank_enabled", False)
        )
        if reference is None and getattr(nav, "content_layout", None) != FLOW and not selected and not has_solver:
            return
        try:
            self.run_quiz_review(
                nav, control, task_id, chapter, reference=reference, quiz_key=quiz_key,
                options_override=options_override,
            )
        except Cancelled:
            raise
        except CourseError as error:
            nav.record_learning_review(chapter, "quiz", str(error))
            raise
        nav.record_learning_task(chapter, "quiz", "completed", source="quiz_page")

    def run_quiz_review(self, nav, control, task_id, chapter, *, reference=None, quiz_key=None, options_override=None):
        flow = getattr(nav, "content_layout", None) == FLOW
        nav.report(f"正在核对章节 {chapter} 的测验")
        if reference is None:
            reference = nav.open_quiz(chapter)
        durable = isinstance(getattr(nav, "course_path", None), str)
        records = nav.progress_history.records if durable else None
        submission_key = (nav.device.address, nav.course_path, chapter, quiz_key or "chapter_quiz") if durable else None
        if (flow or quiz_key is not None) and quiz_status(nav, reference, "quiz_finished"):
            nav.report(f"章节 {chapter} 的测验已显示完成")
            return
        progress = QuizProgress(reference=reference)
        if durable:
            progress.on_reference = lambda question, result, issue: self.store.save_quiz_reference(
                task_id, chapter, quiz_key or "chapter_quiz", question, result, issue)

        override = dict(options_override or {})

        def current_options():
            base = self.options() if self.options else {}
            if not override:
                return base
            merged = dict(base)
            if "use_ai" in override:
                merged["ai_enabled"] = bool(override["use_ai"])
            if "use_bank" in override:
                merged["question_bank_enabled"] = bool(override["use_bank"])
            if "use_ocs" in override:
                merged["ocs_bank_enabled"] = bool(override["use_ocs"])
            if "auto_save" in override:
                merged["quiz_auto_fill_submit"] = bool(override["auto_save"] or override.get("submit_after_verify"))
            if "submit_after_verify" in override:
                merged["quiz_submit_after_verify"] = bool(override["submit_after_verify"])
                if override["submit_after_verify"]:
                    merged["quiz_auto_fill_submit"] = True
            return merged

        def automatic_enabled():
            opts = current_options()
            has_any = bool(
                opts.get("ai_enabled", False)
                or opts.get("question_bank_enabled", False)
                or opts.get("ocs_bank_enabled", False)
            )
            return has_any and bool(opts.get("quiz_auto_fill_submit", False))

        course_obj = getattr(nav, "course", None)
        bank_context = {
            "task_id": str(task_id or ""),
            "course_key": str(getattr(nav, "course_path", "") or ""),
            "course_name": course_obj.get("name", "") if isinstance(course_obj, dict) else "",
            "chapter": str(chapter or ""),
        }

        retrying = False
        if records is not None and records.quiz_submission(submission_key) is not None:
            try:
                if check_quiz_completion(nav, reference):
                    records.verify_quiz_submission(submission_key)
                    return
            except QuizReviewRequired:
                pass
            self.wait_for_quiz(nav, control, task_id, chapter, reference,
                               "原测验有提交记录，请核对学习通的结果", can_retry=False)
            records.verify_quiz_submission(submission_key)
            return
        while True:
            opts = current_options()
            use_ai = bool(opts.get("ai_enabled", False))
            bank = self._make_question_bank(opts)
            auto_submit = bool(opts.get("quiz_auto_fill_submit", False) and opts.get("quiz_submit_after_verify", False))
            post_action = "submit" if auto_submit else ("save_draft" if opts.get("quiz_auto_fill_submit", False) else "none")
            if automatic_enabled():
                try:
                    settings = AISettings.load(self.store.path.parent) if use_ai else None
                    completed, unresolved = self.quiz_attempts(
                        nav, chapter, reference, settings, progress,
                        retrying=retrying, durable=durable, enabled=automatic_enabled,
                        bank=bank, use_ai=use_ai, post_action=post_action, bank_context=bank_context,
                    )
                except CourseError as error:
                    if isinstance(error, (Cancelled, AdbDisconnected)):
                        raise
                    if self.wait_for_quiz(nav, control, task_id, chapter, reference, str(error), can_retry=True):
                        return
                    retrying = True
                    continue
                if completed:
                    if records is not None and submission_key is not None:
                        records.confirm_observed_quiz(submission_key)
                    return
                if unresolved and set(unresolved) <= progress.existing_choices.keys():
                    numbers = "、".join(map(str, unresolved))
                    nav.record_learning_task(chapter, "quiz", "pending", source="quiz_page")
                    self.wait_for_quiz(nav, control, task_id, chapter, reference,
                                       f"已回读整卷，保留了与参考答案不同的原选择，请核对第 {numbers} 题并确认提交",
                                       can_retry=False)
                    return
                if progress.verified_footer is not None:
                    nav.record_learning_task(chapter, "quiz", "pending", source="quiz_page")
                    self.wait_for_quiz(nav, control, task_id, chapter, reference,
                                       "已经逐题回读草稿，请在学习通审核并确认提交", can_retry=False)
                    return
                retrying = True
            can_retry = True
            unresolved = ()
            try:
                if not use_ai and bank is None:
                    raise QuizReviewRequired("已定位测验，请在模拟器手动答题并提交，或开启题库/AI 后重试解析")
                settings = AISettings.load(self.store.path.parent) if use_ai else None
            except CourseError as error:
                message = str(error)
            else:
                try:
                    completed, unresolved = self.quiz_attempts(
                        nav, chapter, reference, settings, progress,
                        retrying=retrying, durable=durable,
                        bank=bank, use_ai=use_ai, post_action="none", bank_context=bank_context,
                    )
                except QuizReviewRequired as error:
                    message = str(error)
                else:
                    if completed:
                        nav.report(f"章节 {chapter} 的测验已显示完成")
                        return
                    nav.record_learning_task(chapter, "quiz", "pending", source="quiz_page")
                    can_retry = bool(unresolved)
                    message = ("请打开「参考答案」核对，再到模拟器手动填写并提交" if durable else
                               "请先审核运行日志中的参考答案，再到模拟器手动填写并提交")
            if unresolved:
                message += "。待处理题号 " + "、".join(map(str, unresolved))
            first_issue = next(((number, progress.issues[number]) for number in unresolved
                                if number in progress.issues), None)
            if first_issue:
                number, reason = first_issue
                message += f"。首次问题为第 {number} 题（{reason}）"
            if self.wait_for_quiz(nav, control, task_id, chapter, reference, message, can_retry=can_retry):
                return
            retrying = True

    def quiz_attempts(
        self, nav, chapter, reference, settings, progress, *,
        retrying, durable, enabled=None, bank=None, use_ai=True, post_action="save_draft", bank_context=None,
    ):
        failures = []
        retries = 3 if durable else int(enabled is not None)
        for attempt in range(retries + 1 + int(durable)):
            nav.ready()
            if enabled is not None and not enabled():
                return False, ()
            try:
                if durable and attempt == retries + 1:
                    if progress.dirty:
                        save_quiz_draft(nav, reference)
                    nav.report(f"章节 {chapter} 正在重启学习通并恢复原测验")
                    restored = nav.recover_app()
                    if nav.reopen_current_quiz is not None:
                        directory = nav.load_course_chapters(*restored, retry=False)
                        frame = nav.reopen_current_quiz(directory)
                    else:
                        frame = nav.open_quiz(chapter, retry=False)
                    progress.verified.clear()
                    progress.checkpoint = None
                else:
                    frame = nav.capture() if attempt or retrying else reference
                extra = {}
                if durable:
                    extra["streaming"] = True
                if bank is not None:
                    extra["bank"] = bank
                if not use_ai:
                    extra["use_ai"] = False
                if post_action != "save_draft" and enabled is not None:
                    extra["post_action"] = post_action
                if bank_context and bank is not None:
                    extra["bank_context"] = bank_context
                completed, unresolved = answer_quiz(nav, frame, settings, progress=progress, automatic=enabled, **extra)
                if completed or enabled is None or not unresolved or not enabled():
                    return completed, unresolved
                if set(unresolved) <= progress.existing_choices.keys():
                    return False, unresolved
                details = "、".join(f"{number}（{progress.issues[number]}）" if number in progress.issues else str(number)
                                   for number in unresolved)
                raise QuizReviewRequired(f"未核实题号 {details}")
            except (Cancelled, AdbDisconnected):
                raise
            except (CourseError, OSError) as error:
                nav.check_cancelled()
                if enabled is not None and not enabled():
                    return False, ()
                if enabled is None and not isinstance(error, QuizOverlapUnknown):
                    raise
                failures.append(str(error))
                if attempt == retries + int(durable):
                    label = "答题恢复失败" if durable else "自动答题重试失败"
                    raise QuizReviewRequired(f"章节 {chapter} {label}（首次 {failures[0]}，最后 {error}）") from error
                if attempt < retries:
                    nav.report(f"章节 {chapter} 答题遇到问题（{error}），正在重试 {attempt + 1}/{retries}")
                    progress.issues.clear()

    def wait_for_quiz(self, nav, control, task_id, chapter, reference, message, *, can_retry):
        state = "quiz_retry" if can_retry else "awaiting_quiz"
        reminder = ("可回到原测验页面重试解析，或提交后核对完成状态" if can_retry
                    else "看到「已完成」后点击「核对提交结果」")
        check_message = ""
        while True:
            try:
                action = control.wait_for_quiz(lambda: self.store.update(
                    task_id, state, f"{message}。{check_message}{reminder}。"))
                nav.check_cancelled()
            except OperationTimedOut:
                self.store.update(task_id, "running", "等待测验人工确认超时", expected=state)
                raise
            detail = (f"正在重试章节 {chapter} 的题目解析" if can_retry and action == "retry"
                      else f"正在核对章节 {chapter} 的测验完成状态")
            self.store.update(task_id, "running", detail, expected=state)
            if can_retry and action == "retry":
                return False
            try:
                if check_quiz_completion(nav, reference):
                    self.store.update(task_id, "running", f"已核实章节 {chapter} 测验完成，正在返回章节列表",
                                      expected="running")
                    return True
            except QuizReviewRequired as error:
                check_message = f"{error}。"
                nav.record_learning_review(chapter, "quiz", str(error))
            else:
                check_message = "尚未确认原测验已完成。"

    def finish_quiz(self, task_id, *, retry=False):
        if entry := self.active.get(task_id):
            entry[1].finish_quiz("retry" if retry else "check")

    def wait_for_pipeline_confirmation(self, nav, control, task_id, message):
        state = "awaiting_pipeline"
        try:
            action = control.wait_for_user("pipeline", lambda: self.store.update(
                task_id, state, message, expected="running"))
            nav.check_cancelled()
        except OperationTimedOut:
            self.store.update(task_id, "running", "等待工作台确认超时", expected=state)
            raise
        self.store.update(task_id, "running", "已收到工作台确认，继续执行流程", expected=state)
        return action == "continue"

    def finish_pipeline_confirmation(self, task_id):
        if entry := self.active.get(task_id):
            entry[1].finish_user("pipeline", "continue")

    def run_pipeline_quiz(self, nav, control, task_id, step, selection):
        chapter, key, reference = selection.chapter, selection.key or "chapter_quiz", selection.reference
        params = dict(getattr(selection, "params", None) or {})
        previous_heading = getattr(nav, "quiz_heading", None)
        nav.quiz_heading = selection.heading
        try:
            if step == "confirm":
                try:
                    complete = check_quiz_completion(nav, reference)
                except QuizReviewRequired:
                    complete = False
                if not complete:
                    nav.record_learning_task(chapter, "quiz", "pending", source="quiz_page")
                    self.wait_for_quiz(nav, control, task_id, chapter, reference, "请在学习通人工提交原测验", can_retry=False)
                nav.record_learning_task(chapter, "quiz", "completed", source="quiz_page")
                return "原测验提交结果已核实"

            if step == "save_draft":
                frame = nav.capture()
                if not same_quiz(nav, reference, frame):
                    raise QuizReviewRequired("请回到原测验表单再保存草稿")
                if quiz_status(nav, frame, "quiz_finished"):
                    return "原测验已显示完成，无需保存草稿"
                save_quiz_draft(nav, reference)
                prog = getattr(selection, "progress", None)
                if prog is not None:
                    prog.dirty = False
                if params.get("reopen_verify"):
                    reopen = getattr(nav, "reopen_current_quiz", None)
                    if reopen is not None:
                        reopened = reopen()
                        if not same_quiz(nav, reference, reopened):
                            raise QuizReviewRequired("保存后未能重新确认原测验")
                nav.record_learning_task(chapter, "quiz", "pending", source="quiz_page")
                return "测验草稿已保存"

            if step == "submit":
                frame = nav.capture()
                if not same_quiz(nav, reference, frame):
                    raise QuizReviewRequired("请回到原测验表单再提交")
                if quiz_status(nav, frame, "quiz_finished"):
                    nav.record_learning_task(chapter, "quiz", "completed", source="quiz_page")
                    return "原测验已显示完成"
                only_complete = bool(params.get("only_when_complete", True))
                unresolved = tuple(getattr(selection, "unresolved", ()) or ())
                if only_complete and unresolved:
                    nums = "、".join(map(str, unresolved))
                    return False, f"仍有未核实题号（{nums}），已跳过自动提交"
                verify_finished = bool(params.get("verify_finished", True))
                submit_quiz(nav, reference, verify_finished=verify_finished)
                prog = getattr(selection, "progress", None)
                if prog is not None:
                    prog.dirty = False
                nav.record_learning_task(chapter, "quiz", "completed", source="quiz_page")
                return "测验已自动提交并核实完成" if verify_finished else "已点击测验提交按钮"

            frame = nav.capture()
            if not same_quiz(nav, reference, frame):
                raise QuizReviewRequired("请回到原测验表单再生成参考答案")
            if quiz_status(nav, frame, "quiz_finished"):
                return "原测验已显示完成"
            opts = self.options() if self.options else {}
            if step == "fill":
                use_bank = bool(params.get("use_bank", opts.get("question_bank_enabled", True)))
                use_ocs = bool(params.get("use_ocs", opts.get("ocs_bank_enabled", False)))
                use_ai = bool(params.get("use_ai", opts.get("ai_enabled", False)))
                fill_answers = bool(params.get("fill_answers", True))
                bank = self._make_question_bank(opts, use_local=use_bank, use_ocs=use_ocs)
                if not use_ai and bank is None:
                    return False, "未启用本地题库、OCS 题库或 AI，无法自动答题"
                settings = AISettings.load(self.store.path.parent) if use_ai else None
                progress = getattr(selection, "progress", None) or QuizProgress(reference=reference)
                progress.on_reference = lambda question, result, issue: self.store.save_quiz_reference(
                    task_id, chapter, key, question, result, issue)
                course_obj = getattr(nav, "course", None)
                bank_ctx = {
                    "task_id": str(task_id or ""),
                    "course_key": str(getattr(nav, "course_path", "") or ""),
                    "course_name": course_obj.get("name", "") if isinstance(course_obj, dict) else "",
                    "chapter": str(chapter or ""),
                }
                complete, unresolved = answer_quiz(
                    nav,
                    frame,
                    settings,
                    progress=progress,
                    automatic=(lambda: True) if fill_answers else None,
                    streaming=True,
                    bank=bank,
                    use_ai=use_ai,
                    post_action="none",
                    bank_context=bank_ctx,
                )
                selection.progress = progress
                selection.unresolved = tuple(unresolved)
                if complete:
                    return "原测验已显示完成"
                if unresolved:
                    nums = "、".join(map(str, unresolved))
                    return False, f"已完成作答，但有 {len(unresolved)} 题待核对（题号：{nums}）"
                return f"整卷 {len(progress.questions)} 题已全部填入核实，可继续保存或提交"

            # step == "prepare"
            use_ai = bool(opts.get("ai_enabled", False))
            bank = self._make_question_bank(opts)
            if not use_ai and bank is None:
                return "已定位原测验，请在学习通人工作答"
            settings = AISettings.load(self.store.path.parent) if use_ai else None
            progress = QuizProgress(reference=reference)
            progress.on_reference = lambda question, result, issue: self.store.save_quiz_reference(
                task_id, chapter, key, question, result, issue)
            extra = {"streaming": True}
            if bank is not None:
                extra["bank"] = bank
                course_obj = getattr(nav, "course", None)
                extra["bank_context"] = {
                    "task_id": str(task_id or ""),
                    "course_key": str(getattr(nav, "course_path", "") or ""),
                    "course_name": course_obj.get("name", "") if isinstance(course_obj, dict) else "",
                    "chapter": str(chapter or ""),
                }
            if not use_ai:
                extra["use_ai"] = False
            complete, unresolved = answer_quiz(nav, frame, settings, progress=progress, **extra)
            selection.progress = progress
            selection.unresolved = tuple(unresolved)
            if complete:
                return "原测验已显示完成"
            if unresolved:
                return f"已保存参考答案，有 {len(unresolved)} 题待人工核对"
            return "测验参考答案已保存至工作台"
        finally:
            nav.quiz_heading = previous_heading

    def save_failure_frame(self, task_id, nav, error=None):
        frame = nav.failure_frame if nav.failure_frame is not None else self.frame(task_id)
        return self.save_evidence_frame(task_id, frame, error)

    def save_evidence_frame(self, task_id, frame, error=None):
        if frame is None or (self.options and not self.options().get("keep_failure_screenshots", True)):
            return None
        try:
            evidence_id = getattr(error, "event_id", None) or uuid4().hex[:12]
            path = self.failure_path(f"{task_id}-{evidence_id}")
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.ascontiguousarray(frame[:, :, ::-1])).save(path)
            self.store.add_diagnostic(task_id, "snapshot", path.name)
            return path.name
        except (OSError, DatabaseError) as snapshot_error:
            if error is not None:
                error.add_note(f"异常截图无法保存或登记（{snapshot_error}）")

    def failure_path(self, task_id):
        return self.store.path.parent / "failures" / f"{task_id}.png"

    def snapshot_path(self, filename):
        return self.failure_path(Path(filename).stem)

    def latest_failure_frame(self, task_id):
        for (filename,) in self.store.snapshots(task_id):
            path = self.snapshot_path(filename)
            if path.is_file():
                return path
        return None

    def frame(self, task_id):
        with self.preview_lock:
            return self.previews.get(task_id)

    def operation(self, task_id):
        entry = self.active.get(task_id)
        return entry[1].device_operation if entry else None

    def tick(self):
        if self.closed:
            return
        for task_id, (task, control, future) in list(self.active.items()):
            if not future.done():
                continue
            failure = None
            skip_reason = None
            try:
                state = future.result()
                result_detail = ""
                if isinstance(state, tuple):
                    if len(state) == 3:
                        state, result_detail, skip_reason = state
                    else:
                        state, result_detail = state
                if state not in {"completed", "completed_with_skips", "skipped", "needs_review"}:
                    raise CourseError("任务返回了未知状态")
                default_texts = {
                    "completed": "任务已结束",
                    "completed_with_skips": "任务已结束（部分章节已跳过）",
                    "skipped": "课程级恢复失败，已跳过当前课程",
                    "needs_review": "任务已停止自动继续，请查看日志并核对课程进度",
                }
                text = result_detail or default_texts[state]
            except Cancelled as error:
                state = "stopped"
                text = str(error) if error.app_closed or error.isolated else "已停止自动化，保留当前页面"
            except LeaseBusy:
                state, text = "queued", "该模拟器正在执行其他任务，等待空闲"
                self.retry_at[task_id] = monotonic() + 4
            except Exception as error:
                state, text = "failed", str(error)
                failure = {"category": getattr(error, "category", "unexpected"), "evidence": text}
                if event_id := getattr(error, "event_id", None):
                    failure["recovery_id"] = event_id
                if notes := getattr(error, "__notes__", None):
                    failure["notes"] = notes
            if control.cancel.is_set() and state != "failed":
                if self.preserve_running:
                    state, text = "interrupted", "已保存恢复线索，恢复时会重新识别当前页面"
                elif state != "stopped":
                    state, text = "stopped", "已停止自动化，保留当前页面"
            self.store.update(task_id, state, text, failure=failure, skip_reason=skip_reason)
            self.active.pop(task_id)
            self.paused.discard(task_id)
            with self.preview_lock:
                self.previews.pop(task_id, None)
            if self.finished is not None:
                self.finished(task, state, text)

        if self.closing:
            if not self.active:
                self.executor.shutdown(wait=False)
                self.lease.__exit__(None, None, None)
                self.closed = True
            return
        busy_serials = {task["serial"] for task, _, _ in self.active.values()}
        for task in self.store.due(time()):
            if len(self.active) >= self.worker_count:
                break
            if self.eligible is not None and not self.eligible(task):
                continue
            task_id = task["id"]
            if task["serial"] in busy_serials:
                continue
            if self.retry_at.get(task_id, 0) > monotonic():
                busy_serials.add(task["serial"])
                continue
            busy_serials.add(task["serial"])
            self.retry_at.pop(task_id, None)
            control = TaskControl()
            self.store.update(task_id, "running", "正在连接模拟器")
            self.active[task_id] = (task, control, self.executor.submit(self.runner, task, control))

    def pause(self, task_id):
        entry = self.active.get(task_id)
        if entry is None:
            return
        _, control, future = entry
        with control.condition:
            if (not future.done() and not control.cancel.is_set() and control.waiting_for_user is None
                    and task_id not in self.paused):
                control.pause()
                self.paused.add(task_id)
                self.store.update(task_id, "paused", "暂停自动化，当前视频由学习通继续控制")

    def resume(self, task_id):
        if task_id in self.paused:
            _, control, _ = self.active[task_id]
            self.paused.remove(task_id)
            self.store.update(task_id, "running", "正在重新确认模拟器页面")
            control.resume()

    def stop(self, task_id):
        if task_id in self.active:
            _, control, future = self.active[task_id]
            if not future.done() and not control.cancel.is_set():
                control.stop()
                self.paused.discard(task_id)
                self.store.update(task_id, "stopping", "正在停止自动化")
        elif (task := self.store.get(task_id)) and task["state"] == "queued":
            self.retry_at.pop(task_id, None)
            self.store.update(task_id, "stopped", "已取消等待的任务")

    def close(self, *, preserve_running=False):
        self.closing = True
        self.preserve_running = preserve_running
        for task_id in list(self.active):
            self.stop(task_id)
        self.tick()
