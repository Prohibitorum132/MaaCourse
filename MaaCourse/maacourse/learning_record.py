from contextlib import closing
from dataclasses import dataclass
import json
from pathlib import Path
from sqlite3 import connect
from tempfile import NamedTemporaryFile


TASK_TYPES = ("handout", "courseware", "video", "quiz")
CONFIRMED = {"viewed", "completed", "not_applicable"}
PENDING_CONFLICT = "页面再次显示未完成任务，请复核"
NOW = "strftime('%Y-%m-%dT%H:%M:%SZ', 'now')"


@dataclass(frozen=True)
class TaskRecord:
    task_type: str
    status: str
    completed_count: int | None
    total_count: int | None
    completed_at: str | None
    verified_at: str | None
    source: str | None
    review_reason: str | None
    reviewed_at: str | None


@dataclass(frozen=True)
class ChapterRecord:
    chapter: str
    checked_at: str | None
    tasks: tuple[TaskRecord, ...] = ()

    @property
    def status(self):
        if any(task.review_reason for task in self.tasks):
            return "needs_review"
        if not any(task.status != "unknown" for task in self.tasks):
            return "unknown"
        if len(self.tasks) == len(TASK_TYPES) and all(task.status in CONFIRMED for task in self.tasks):
            return "completed"
        return "pending"


@dataclass(frozen=True)
class CourseSummary:
    total: int
    checked: int
    completed: int
    documents: int
    needs_review: int
    platform_completed: int | None
    platform_total: int | None
    platform_warning: str | None


class LearningRecordStore:
    def __init__(self, path):
        self.path = path

    def connection(self):
        db = connect(self.path, timeout=5)
        db.execute("PRAGMA busy_timeout = 5000")
        db.execute("PRAGMA foreign_keys = ON")
        return db

    def migrate(self, *, backup=False):
        self.migrate_v1(backup=backup)
        with closing(self.connection()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version >= 3:
                return
            if version < 2:
                if backup:
                    self.backup_version(1)
                db.execute(f"""CREATE TABLE chapter_content (
                    device TEXT, course_key TEXT, chapter TEXT, content_id TEXT, kind TEXT NOT NULL,
                    label TEXT NOT NULL, status TEXT NOT NULL, evidence TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT ({NOW}),
                    PRIMARY KEY(device, course_key, chapter, content_id))""")
                db.execute("""CREATE TABLE chapter_run (
                    run_id TEXT, course_key TEXT, chapter TEXT, detail TEXT NOT NULL,
                    PRIMARY KEY(run_id, course_key, chapter))""")
                db.execute(f"""CREATE TABLE quiz_submission (
                    device TEXT, course_key TEXT, chapter TEXT, quiz_key TEXT,
                    state TEXT NOT NULL CHECK(state IN ('uncertain', 'verified')),
                    updated_at TEXT NOT NULL DEFAULT ({NOW}),
                    PRIMARY KEY(device, course_key, chapter, quiz_key))""")
                db.execute("PRAGMA user_version = 2")
            elif backup:
                self.backup_version(2)
            for name, definition in (
                ("anchor_y", "REAL"), ("anchor_span", "TEXT"), ("fingerprint", "TEXT"),
                ("prev_id", "TEXT"), ("next_id", "TEXT"), ("scan_id", "TEXT"), ("state", "TEXT"),
                ("aspect_ratio", "REAL"), ("legacy_id", "TEXT"), ("ordinal", "INTEGER"),
            ):
                db.execute(f"ALTER TABLE chapter_content ADD COLUMN {name} {definition}")
            db.execute(f"""CREATE TABLE chapter_scan (
                device TEXT NOT NULL, course_key TEXT NOT NULL, chapter TEXT NOT NULL, container TEXT NOT NULL,
                scan_id TEXT NOT NULL, metadata TEXT NOT NULL, covered_offsets TEXT NOT NULL,
                block_count INTEGER NOT NULL, completed_at TEXT NOT NULL DEFAULT ({NOW}),
                PRIMARY KEY(device, course_key, chapter, container), UNIQUE(scan_id))""")
            db.execute("CREATE INDEX idx_chapter_content_scan ON chapter_content(scan_id, ordinal)")
            db.execute("PRAGMA user_version = 3")

    def migrate_v1(self, *, backup=False):
        with closing(self.connection()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("PRAGMA user_version").fetchone()[0] >= 1:
                return
            if backup:
                self.backup_v0()
            db.execute(f"""
                CREATE TABLE chapter_record (
                    device TEXT NOT NULL, course TEXT NOT NULL, chapter TEXT NOT NULL,
                    first_seen_at TEXT NOT NULL DEFAULT ({NOW}), checked_at TEXT,
                    updated_at TEXT NOT NULL DEFAULT ({NOW}), run_id TEXT,
                    PRIMARY KEY (device, course, chapter)
                )
            """)
            db.execute(f"""
                CREATE TABLE chapter_task (
                    device TEXT NOT NULL, course TEXT NOT NULL, chapter TEXT NOT NULL,
                    task_type TEXT NOT NULL CHECK (task_type IN ('handout', 'courseware', 'video', 'quiz')),
                    status TEXT NOT NULL DEFAULT 'unknown'
                        CHECK (status IN ('unknown', 'pending', 'viewed', 'completed', 'not_applicable')),
                    completed_count INTEGER CHECK (completed_count >= 0),
                    total_count INTEGER CHECK (total_count >= 0),
                    completed_at TEXT, verified_at TEXT, updated_at TEXT NOT NULL DEFAULT ({NOW}),
                    source TEXT, review_reason TEXT, reviewed_at TEXT, run_id TEXT,
                    PRIMARY KEY (device, course, chapter, task_type),
                    FOREIGN KEY (device, course, chapter) REFERENCES chapter_record,
                    CHECK (completed_count <= total_count)
                )
            """)
            db.execute("CREATE INDEX idx_chapter_task_status ON chapter_task(device, course, status)")
            db.execute("""
                INSERT INTO chapter_record (device, course, chapter, first_seen_at, checked_at, updated_at, run_id)
                SELECT device, course, chapter, first_seen, utc, utc, run_id FROM (
                    SELECT device, course, chapter, utc, run_id,
                           min(utc) OVER (PARTITION BY device, course, chapter) AS first_seen,
                           row_number() OVER (PARTITION BY device, course, chapter ORDER BY id DESC) AS newest
                    FROM learning_event WHERE state='chapter_verified' AND chapter IS NOT NULL
                ) WHERE newest=1
            """)
            db.execute("""
                INSERT OR IGNORE INTO chapter_record (device, course, chapter, first_seen_at, updated_at)
                SELECT device, course, chapter, min(viewed_at), max(viewed_at)
                FROM chapter_document WHERE tab IN ('handout', 'courseware') GROUP BY device, course, chapter
            """)
            db.execute("""
                INSERT INTO chapter_task
                    (device, course, chapter, task_type, status, completed_at, verified_at, updated_at, source)
                SELECT device, course, chapter, tab, 'viewed', viewed_at, viewed_at, viewed_at, 'legacy_document'
                FROM chapter_document WHERE tab IN ('handout', 'courseware')
            """)
            db.execute("PRAGMA user_version = 1")

    def backup_v0(self):
        self.backup_version(0)

    def backup_version(self, version):
        destination = self.path.with_suffix(f".v{version}.sqlite3")
        if destination.exists():
            return
        with NamedTemporaryFile(dir=self.path.parent, suffix=".sqlite3", delete=False) as temporary:
            temporary_path = Path(temporary.name)
        try:
            with closing(self.connection()) as original, closing(connect(temporary_path)) as snapshot:
                original.backup(snapshot)
            temporary_path.replace(destination)
        finally:
            temporary_path.unlink(missing_ok=True)

    def begin_quiz_submission(self, key):
        with closing(self.connection()) as db, db:
            return db.execute("INSERT OR IGNORE INTO quiz_submission VALUES (?, ?, ?, ?, 'uncertain', "
                              f"{NOW})", key).rowcount == 1

    def verify_quiz_submission(self, key):
        with closing(self.connection()) as db, db:
            db.execute(f"""UPDATE quiz_submission SET state='verified', updated_at={NOW}
                           WHERE (device, course_key, chapter, quiz_key) = (?, ?, ?, ?)""", key)

    def quiz_submission(self, key):
        with closing(self.connection()) as db:
            row = db.execute("SELECT state FROM quiz_submission WHERE (device, course_key, chapter, quiz_key) "
                             "= (?, ?, ?, ?)", key).fetchone()
        return row[0] if row else None

    def save_content(self, device, course, chapter, content_id, kind, label, status, evidence):
        with closing(self.connection()) as db, db:
            db.execute(f"""
                INSERT INTO chapter_content
                    (device, course_key, chapter, content_id, kind, label, status, evidence, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, {NOW})
                ON CONFLICT(device, course_key, chapter, content_id) DO UPDATE SET
                    label=excluded.label,
                    status=CASE WHEN chapter_content.status='viewed' AND excluded.status='pending'
                                THEN 'viewed' ELSE excluded.status END,
                    evidence=excluded.evidence, updated_at={NOW}
            """, (device, course, chapter, content_id, kind, label, status, evidence))

    def chapter_scan(self, key, container):
        with closing(self.connection()) as db, db:
            db.execute("BEGIN")
            scan = db.execute(
                "SELECT scan_id, metadata, covered_offsets FROM chapter_scan "
                "WHERE (device, course_key, chapter, container) = (?, ?, ?, ?)", (*key, container)
            ).fetchone()
            if scan is None:
                return None
            rows = db.execute("""
                SELECT content_id, kind, label, status, evidence, anchor_y, anchor_span, fingerprint,
                       aspect_ratio, prev_id, next_id, state, legacy_id, ordinal
                FROM chapter_content WHERE scan_id=? ORDER BY ordinal
            """, (scan[0],))
            blocks = [dict(zip((column[0] for column in rows.description), row)) for row in rows]
        for block in blocks:
            if block["anchor_span"] is not None:
                block["anchor_span"] = json.loads(block["anchor_span"])
        return {"metadata": json.loads(scan[1]), "coverage": json.loads(scan[2]), "blocks": blocks}

    def publish_chapter_scan(self, key, container, scan_id, metadata, coverage, blocks):
        """Publish complete coverage and its contents in one transaction."""
        with closing(self.connection()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(f"""
                INSERT INTO chapter_scan VALUES (?, ?, ?, ?, ?, ?, ?, ?, {NOW})
                ON CONFLICT(device, course_key, chapter, container) DO UPDATE SET
                    scan_id=excluded.scan_id, metadata=excluded.metadata, covered_offsets=excluded.covered_offsets,
                    block_count=excluded.block_count, completed_at=excluded.completed_at
            """, (*key, container, scan_id, json.dumps(metadata), json.dumps(coverage), len(blocks)))
            for block in blocks:
                identity = block["content_id"]
                alias = block["legacy_id"]
                if alias and alias != identity:
                    # Historical rows may still be referenced by quiz reservations. Keep the alias on the new row.
                    legacy = db.execute("SELECT status FROM chapter_content "
                                        "WHERE (device, course_key, chapter, content_id) = (?, ?, ?, ?)",
                                        (*key, alias)).fetchone()
                else:
                    legacy = None
                span = json.dumps(block["anchor_span"]) if block["anchor_span"] is not None else None
                status = block["status"]
                if legacy and status == "pending" and legacy[0] == "viewed" and block["kind"] == "attachment":
                    status = "viewed"
                existing_row = db.execute(
                    "SELECT status FROM chapter_content WHERE (device, course_key, chapter, content_id) = (?, ?, ?, ?)",
                    (*key, identity),
                ).fetchone()
                if existing_row and status == "pending" and existing_row[0] == "viewed":
                    status = "viewed"
                db.execute(f"""
                    INSERT INTO chapter_content
                        (device, course_key, chapter, content_id, kind, label, status, evidence, anchor_y,
                         anchor_span, fingerprint, prev_id, next_id, scan_id, state, aspect_ratio, legacy_id, ordinal)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(device, course_key, chapter, content_id) DO UPDATE SET
                        label=excluded.label,
                        status=CASE WHEN chapter_content.status='viewed' AND excluded.status='pending'
                                    THEN 'viewed' ELSE excluded.status END,
                        evidence=excluded.evidence,
                        anchor_y=excluded.anchor_y, anchor_span=excluded.anchor_span, fingerprint=excluded.fingerprint,
                        prev_id=excluded.prev_id, next_id=excluded.next_id, scan_id=excluded.scan_id,
                        state=excluded.state, aspect_ratio=excluded.aspect_ratio, legacy_id=excluded.legacy_id,
                        ordinal=excluded.ordinal, updated_at={NOW}
                """, (*key, identity, block["kind"], block["label"], status, block["evidence"],
                      block["anchor_y"], span, block["fingerprint"], block["prev_id"], block["next_id"],
                      scan_id, block["state"], block["aspect_ratio"], alias, block["ordinal"]))
                block["status"] = status

    def update_chapter_block(self, key, content_id, status, evidence, *, anchor_y=None, state=None):
        with closing(self.connection()) as db, db:
            db.execute(f"""
                UPDATE chapter_content SET status=?, evidence=?, updated_at={NOW},
                    anchor_span=CASE WHEN anchor_span IS NULL OR ? IS NULL THEN anchor_span
                                     ELSE json_array(json_extract(anchor_span, '$[0]') + ? - anchor_y,
                                                     json_extract(anchor_span, '$[1]') + ? - anchor_y) END,
                    anchor_y=coalesce(?, anchor_y), state=coalesce(?, state)
                WHERE (device, course_key, chapter, content_id) = (?, ?, ?, ?)
            """, (status, evidence, anchor_y, anchor_y, anchor_y, anchor_y, state, *key, content_id))

    def confirm_observed_quiz(self, key):
        """Record a completed form after its current anchored status was verified."""
        with closing(self.connection()) as db, db:
            db.execute(f"""
                INSERT INTO quiz_submission VALUES (?, ?, ?, ?, 'verified', {NOW})
                ON CONFLICT(device, course_key, chapter, quiz_key) DO UPDATE SET
                    state='verified', updated_at=excluded.updated_at
            """, key)

    def chapter_has_legacy_quiz_submission(self, key):
        with closing(self.connection()) as db:
            return db.execute("""
                SELECT 1 FROM quiz_submission
                WHERE (device, course_key, chapter) = (?, ?, ?) AND instr(quiz_key, 'anchor:') != 1
                LIMIT 1
            """, key).fetchone() is not None

    def save_chapter_run(self, run_id, course, chapter, detail):
        with closing(self.connection()) as db, db:
            db.execute("INSERT OR REPLACE INTO chapter_run VALUES (?, ?, ?, ?)", (run_id, course, chapter, detail))

    def content_summary(self, device, course_key):
        with closing(self.connection()) as db:
            return db.execute("""SELECT chapter, count(*), sum(status='done'), sum(status='viewed'),
                                        sum(status IN ('partial', 'needs_review'))
                                 FROM chapter_content AS content WHERE device=? AND course_key=?
                                   AND (scan_id IN (SELECT scan_id FROM chapter_scan)
                                        OR (scan_id IS NULL AND NOT EXISTS (
                                          SELECT 1 FROM chapter_scan AS scan
                                          WHERE (scan.device, scan.course_key, scan.chapter) =
                                                (content.device, content.course_key, content.chapter))))
                                 GROUP BY chapter""", (device, course_key)).fetchall()

    def latest_chapter_runs(self, device, course_key):
        with closing(self.connection()) as db:
            rows = db.execute("""SELECT chapter, detail FROM (
                SELECT chapter, detail, row_number() OVER (PARTITION BY chapter ORDER BY rowid DESC) AS newest
                FROM chapter_run WHERE course_key=? AND json_extract(detail, '$.device')=?
            ) WHERE newest=1""", (course_key, device)).fetchall()
        return {chapter: json.loads(detail) for chapter, detail in rows}

    def confirm_chapter_run(self, run_id, course, chapter):
        with closing(self.connection()) as db, db:
            db.execute("""UPDATE chapter_run SET detail=json_set(detail, '$.platform_complete', 1)
                          WHERE run_id=? AND course_key=? AND chapter=?""", (run_id, course, chapter))

    @staticmethod
    def mark_chapter_checked(db, device, course, chapter, run_id):
        db.execute(f"""
            INSERT INTO chapter_record (device, course, chapter, checked_at, run_id)
            VALUES (?, ?, ?, {NOW}, ?)
            ON CONFLICT(device, course, chapter) DO UPDATE SET
                checked_at=excluded.checked_at, updated_at=excluded.updated_at, run_id=excluded.run_id
        """, (device, course, chapter, run_id))

    def update_task(self, device, course, chapter, task_type, status, *,
                    completed_count=None, total_count=None, source=None, run_id=None, confirmed_change=False):
        with closing(self.connection()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if status == "pending" and not confirmed_change:
                previous = db.execute("""
                    SELECT status FROM chapter_task WHERE device=? AND course=? AND chapter=? AND task_type=?
                """, (device, course, chapter, task_type)).fetchone()
                if previous and previous[0] == "completed":
                    self.write_review(db, device, course, chapter, task_type, PENDING_CONFLICT, run_id)
                    return
            self.write_task(db, device, course, chapter, task_type, status,
                            completed_count, total_count, source, run_id)

    @staticmethod
    def touch_chapter(db, device, course, chapter, run_id):
        db.execute(f"""
            INSERT INTO chapter_record (device, course, chapter, run_id) VALUES (?, ?, ?, ?)
            ON CONFLICT(device, course, chapter) DO UPDATE SET
                updated_at=excluded.updated_at, run_id=coalesce(excluded.run_id, chapter_record.run_id)
        """, (device, course, chapter, run_id))

    @classmethod
    def write_task(cls, db, device, course, chapter, task_type, status,
                   completed_count=None, total_count=None, source=None, run_id=None):
        cls.touch_chapter(db, device, course, chapter, run_id)
        db.execute(f"""
            INSERT INTO chapter_task (
                device, course, chapter, task_type, status, completed_count, total_count, source, run_id,
                verified_at, completed_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, {NOW}, CASE WHEN ? IN ('viewed', 'completed') THEN {NOW} END)
            ON CONFLICT(device, course, chapter, task_type) DO UPDATE SET
                status=excluded.status, source=excluded.source, run_id=excluded.run_id,
                verified_at=excluded.verified_at, updated_at=excluded.updated_at,
                completed_count=CASE WHEN chapter_task.status=excluded.status
                    AND excluded.completed_count IS NULL AND excluded.total_count IS NULL
                    THEN chapter_task.completed_count ELSE excluded.completed_count END,
                total_count=CASE WHEN chapter_task.status=excluded.status
                    AND excluded.completed_count IS NULL AND excluded.total_count IS NULL
                    THEN chapter_task.total_count ELSE excluded.total_count END,
                completed_at=CASE WHEN chapter_task.status=excluded.status
                    THEN coalesce(chapter_task.completed_at, excluded.completed_at) ELSE excluded.completed_at END,
                review_reason=NULL, reviewed_at=NULL
        """, (device, course, chapter, task_type, status, completed_count, total_count, source, run_id, status))

    def mark_needs_review(self, device, course, chapter, task_type, reason, *, run_id=None):
        with closing(self.connection()) as db, db:
            self.write_review(db, device, course, chapter, task_type, reason, run_id)

    @classmethod
    def write_review(cls, db, device, course, chapter, task_type, reason, run_id):
        cls.touch_chapter(db, device, course, chapter, run_id)
        db.execute(f"""
            INSERT INTO chapter_task (device, course, chapter, task_type, review_reason, reviewed_at, run_id)
            VALUES (?, ?, ?, ?, ?, {NOW}, ?)
            ON CONFLICT(device, course, chapter, task_type) DO UPDATE SET
                review_reason=excluded.review_reason, reviewed_at=excluded.reviewed_at,
                updated_at=excluded.updated_at, run_id=excluded.run_id
        """, (device, course, chapter, task_type, reason, run_id))

    def catalog(self):
        with closing(self.connection()) as db:
            return db.execute("""
                SELECT device, course FROM chapter_record UNION SELECT device, course FROM course_progress
                ORDER BY device, course
            """).fetchall()

    def get_chapter_records(self, device, course):
        with closing(self.connection()) as db:
            rows = db.execute("""
                SELECT c.chapter, c.checked_at, t.task_type, t.status, t.completed_count, t.total_count,
                       t.completed_at, t.verified_at, t.source, t.review_reason, t.reviewed_at
                FROM chapter_record c LEFT JOIN chapter_task t USING (device, course, chapter)
                WHERE c.device=? AND c.course=?
                ORDER BY c.chapter, t.task_type
            """, (device, course)).fetchall()
        chapters = {}
        for chapter, checked, *task in rows:
            _, tasks = chapters.setdefault(chapter, (checked, []))
            if task[0] is not None:
                tasks.append(TaskRecord(*task))
        return {chapter: ChapterRecord(chapter, checked, tuple(tasks)) for chapter, (checked, tasks) in chapters.items()}

    def get_course_summary(self, device, course, *, chapter_ids=(), records=None):
        records = self.get_chapter_records(device, course) if records is None else records
        with closing(self.connection()) as db:
            platform = db.execute(
                "SELECT completed, total, warning FROM course_progress WHERE device=? AND course=?",
                (device, course)).fetchone() or (None, None, None)
        return CourseSummary(
            len(set(chapter_ids) | records.keys()), sum(bool(chapter.checked_at) for chapter in records.values()),
            sum(chapter.status == "completed" for chapter in records.values()),
            sum(task.status == "viewed" for chapter in records.values() for task in chapter.tasks),
            sum(chapter.status == "needs_review" for chapter in records.values()), *platform,
        )

    def get_verified_chapters(self, device):
        with closing(self.connection()) as db:
            return db.execute("SELECT course, chapter FROM chapter_record WHERE device=? AND checked_at IS NOT NULL",
                              (device,)).fetchall()
