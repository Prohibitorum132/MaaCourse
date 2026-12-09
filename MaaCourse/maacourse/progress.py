from contextlib import closing
from dataclasses import dataclass
from sqlite3 import connect

from .device import CourseError, RUNTIME
from .learning_record import LearningRecordStore


class ReviewRequired(CourseError):
    history_state = "unverified"


class ProgressUnknown(ReviewRequired):
    category = "progress_unknown"
    history_state = "progress_unknown"


@dataclass(frozen=True)
class CourseProgress:
    completed: int | None
    total: int | None
    warning: str | None

    def status(self):
        if not self.warning:
            return f"{self.completed}/{self.total}"
        prior = f"。最近可信进度 {self.completed}/{self.total}" if self.total is not None else ""
        return f"课程进度未知（{self.warning}）{prior}"


class ProgressHistory:
    def _connect(self):
        db = connect(self.path, timeout=5)
        db.execute("PRAGMA busy_timeout = 5000")
        return db

    def __init__(self, path=RUNTIME / "learning.sqlite3"):
        self.path = path
        existing = self.path.is_file()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.execute("PRAGMA journal_mode = WAL")
            db.execute("""
                CREATE TABLE IF NOT EXISTS learning_event (
                    id INTEGER PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    device TEXT NOT NULL,
                    course TEXT NOT NULL,
                    chapter TEXT,
                    state TEXT NOT NULL,
                    controls TEXT,
                    position INTEGER,
                    duration INTEGER,
                    message TEXT NOT NULL,
                    utc TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS learning_event_run_lookup ON learning_event(run_id, id)")
            db.execute("""
                CREATE TABLE IF NOT EXISTS course_progress (
                    device TEXT NOT NULL,
                    course TEXT NOT NULL,
                    completed INTEGER,
                    total INTEGER,
                    warning TEXT,
                    PRIMARY KEY(device, course)
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS chapter_document (
                    device TEXT NOT NULL,
                    course TEXT NOT NULL,
                    chapter TEXT NOT NULL,
                    tab TEXT NOT NULL,
                    viewed_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
                    PRIMARY KEY(device, course, chapter, tab)
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS platform_chapter_badge (
                    device TEXT NOT NULL,
                    course_path TEXT NOT NULL,
                    chapter TEXT NOT NULL,
                    completed INTEGER NOT NULL CHECK (completed IN (0, 1)),
                    PRIMARY KEY (device, course_path, chapter)
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS platform_chapter_no_task (
                    device TEXT NOT NULL,
                    course_path TEXT NOT NULL,
                    chapter TEXT NOT NULL,
                    PRIMARY KEY (device, course_path, chapter)
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS chapter_inventory (
                    course_path TEXT NOT NULL,
                    chapter_id TEXT NOT NULL,
                    name TEXT NOT NULL,
                    ordinal INTEGER NOT NULL,
                    seen_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
                    PRIMARY KEY (course_path, chapter_id)
                )
            """)
        self.records = LearningRecordStore(self.path)
        self.records.migrate(backup=existing)

    def viewed_documents(self, device, course, chapter):
        with closing(self._connect()) as db:
            return {row[0] for row in db.execute(
                "SELECT tab FROM chapter_document WHERE device=? AND course=? AND chapter=?",
                (device, course, chapter))}

    def mark_document_viewed(self, device, course, chapter, tab):
        with closing(self.records.connection()) as db, db:
            db.execute("INSERT OR IGNORE INTO chapter_document (device, course, chapter, tab) VALUES (?, ?, ?, ?)",
                       (device, course, chapter, tab))
            self.records.write_task(db, device, course, chapter, tab, "viewed", source="pdf_viewer")

    def read_course_progress(self, device, course):
        with closing(self._connect()) as db:
            row = db.execute("SELECT completed, total, warning FROM course_progress WHERE device=? AND course=?",
                             (device, course)).fetchone()
        return CourseProgress(*row) if row else None

    def update_course_progress(self, device, course, reading):
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT completed, total, warning FROM course_progress WHERE device=? AND course=?",
                             (device, course)).fetchone()
            previous = CourseProgress(*row) if row else CourseProgress(None, None, None)
            warning = None
            if reading is None:
                warning = "任务点总进度无法识别"
            else:
                completed, total = reading
                if not 0 <= completed <= total or total == 0:
                    warning = f"任务点总进度 {completed}/{total} 无法核实"
                elif previous.completed is not None and completed < previous.completed and (
                        previous.total == total or completed == 0):
                    warning = f"任务点总进度降为 {completed}/{total}"
            if warning:
                progress = CourseProgress(previous.completed, previous.total, warning)
            else:
                progress = CourseProgress(completed, total, None)
            if progress != previous:
                db.execute("""
                    INSERT INTO course_progress (device, course, completed, total, warning)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(device, course) DO UPDATE SET
                        completed=excluded.completed, total=excluded.total, warning=excluded.warning
                """, (device, course, progress.completed, progress.total, progress.warning))
        return progress

    def unknown_course_progress(self, device):
        with closing(self._connect()) as db:
            return {course: CourseProgress(completed, total, warning).status()
                    for course, completed, total, warning in db.execute(
                        "SELECT course, completed, total, warning FROM course_progress WHERE device=? AND warning IS NOT NULL",
                        (device,))}

    def add(self, run_id, device, course, chapter, state, message, observation=None):
        with closing(self.records.connection() if state == "chapter_verified" else self._connect()) as db, db:
            db.execute("""
                INSERT INTO learning_event
                    (run_id, device, course, chapter, state, controls, position, duration, message)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (run_id, device, course, chapter, state,
                  observation.controls if observation else None, observation.position if observation else None,
                  observation.duration if observation else None, message))
            if state == "chapter_verified" and chapter:
                self.records.mark_chapter_checked(db, device, course, chapter, run_id)

    def recent(self, device=None, limit=30):
        with closing(self._connect()) as db:
            return db.execute("""
                SELECT utc, device, chapter, state, message
                FROM learning_event
                WHERE (? IS NULL OR device = ?)
                ORDER BY id DESC LIMIT ?
            """, (device, device, limit)).fetchall()

    def last_chapter(self, device, course, *, run_id=None):
        with closing(self._connect()) as db:
            row = db.execute("""
                SELECT chapter FROM learning_event
                WHERE device = ? AND course = ? AND chapter IS NOT NULL AND (? IS NULL OR run_id = ?)
                ORDER BY id DESC LIMIT 1
            """, (device, course, run_id, run_id)).fetchone()
        return row[0] if row else None

    def latest(self, run_id):
        with closing(self._connect()) as db:
            return db.execute("""
                WITH latest AS (
                    SELECT chapter, state FROM learning_event WHERE run_id=:run ORDER BY id DESC LIMIT 1
                ), timing AS (
                    SELECT state, position, duration, utc FROM learning_event
                    WHERE run_id=:run AND position IS NOT NULL AND duration > 0
                        AND state != 'playing_estimated' AND id > coalesce((
                            SELECT max(id) FROM learning_event WHERE run_id=:run
                            AND state IN ('starting', 'opened', 'resumed', 'verified', 'chapter_verified')
                        ), 0)
                    ORDER BY id DESC LIMIT 1
                )
                SELECT latest.chapter,
                       CASE WHEN latest.state='unknown' AND timing.state='playing' THEN 'playing_estimated'
                            ELSE latest.state END,
                       timing.position, timing.duration, unixepoch(timing.utc)
                FROM latest LEFT JOIN timing ON 1=1
            """, {"run": run_id}).fetchone()

    def verified_chapters(self, device):
        return self.records.get_verified_chapters(device)

    def save_chapter_badges(self, device, course_path, badges):
        if not badges:
            return
        with closing(self._connect()) as db, db:
            for chapter, completed in badges.items():
                key = (device, course_path, chapter)
                if completed is None:
                    db.execute("DELETE FROM platform_chapter_badge WHERE (device, course_path, chapter) = (?, ?, ?)", key)
                    db.execute("INSERT OR IGNORE INTO platform_chapter_no_task VALUES (?, ?, ?)", key)
                else:
                    db.execute("DELETE FROM platform_chapter_no_task WHERE (device, course_path, chapter) = (?, ?, ?)", key)
                    db.execute("""
                        INSERT INTO platform_chapter_badge (device, course_path, chapter, completed)
                        VALUES (?, ?, ?, ?)
                        ON CONFLICT(device, course_path, chapter) DO UPDATE SET completed=excluded.completed
                    """, (*key, completed))

    def chapter_badges(self, device):
        with closing(self._connect()) as db:
            return db.execute("""
                SELECT course_path, chapter, completed FROM platform_chapter_badge WHERE device=:device
                UNION ALL
                SELECT course_path, chapter, NULL FROM platform_chapter_no_task WHERE device=:device
            """, {"device": device}).fetchall()

    def save_chapter_inventory(self, course_path, items):
        rows = [(str(course_path), str(chapter_id), str(name or ""), int(ordinal))
                for chapter_id, name, ordinal in items if chapter_id]
        if not rows:
            return
        with closing(self._connect()) as db, db:
            db.executemany("""
                INSERT INTO chapter_inventory (course_path, chapter_id, name, ordinal, seen_at)
                VALUES (?, ?, ?, ?, strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
                ON CONFLICT(course_path, chapter_id) DO UPDATE SET
                    name=CASE WHEN excluded.name != '' THEN excluded.name ELSE chapter_inventory.name END,
                    ordinal=excluded.ordinal,
                    seen_at=excluded.seen_at
            """, rows)

    def chapter_inventory(self, course_path):
        with closing(self._connect()) as db:
            return db.execute("""
                SELECT chapter_id, name, ordinal, seen_at FROM chapter_inventory
                WHERE course_path=? ORDER BY ordinal, chapter_id
            """, (str(course_path),)).fetchall()
