"""Local user question bank (SQLite) and OCS-compatible answererWrappers adapter.

Supports:
- Local SQLite storage (WAL + busy_timeout) with CRUD, soft delete, enable/disable,
  deduplication, hit/miss/conflict telemetry, and CSV / JSON / OCS JSON import & export.
- High-precision text normalization & fast exact/fuzzy stem matching with shuffled-option
  live resolution for single, multiple, judge, and fill-in-the-blank questions.
- OCS (Online Course Script) `answererWrappers` HTTP/JSON query compatibility without
  ever executing arbitrary JavaScript (`eval`/`exec`-free safe response extraction).
"""

from __future__ import annotations

from contextlib import closing
import csv
from dataclasses import dataclass
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
from sqlite3 import Row, connect
from time import time
from typing import Any, Sequence
from unicodedata import normalize as unicode_normalize
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from uuid import uuid4

from .ai import AnalysisResult
from .device import CourseError, RUNTIME


KINDS = ("single", "multiple", "judge", "blank")
KIND_LABELS = {
    "single": "单选题",
    "multiple": "多选题",
    "judge": "判断题",
    "blank": "填空题",
}
OCS_TYPE_MAP = {
    "single": "single",
    "multiple": "multiple",
    "judge": "judgement",
    "blank": "completion",
}
STATUSES = ("draft", "pending", "verified", "disputed")
STATUS_LABELS = {
    "draft": "草稿",
    "pending": "待验证",
    "verified": "已验证",
    "disputed": "有争议",
}
DEFAULT_SIMILARITY_THRESHOLD = 0.92

_KIND_ALIASES = {
    "single": "single",
    "单选题": "single",
    "单选": "single",
    "单项选择题": "single",
    "0": "single",
    "multiple": "multiple",
    "多选题": "multiple",
    "多选": "multiple",
    "多项选择题": "multiple",
    "1": "multiple",
    "judge": "judge",
    "judgement": "judge",
    "judgment": "judge",
    "判断题": "judge",
    "判断": "judge",
    "是非题": "judge",
    "3": "judge",
    "blank": "blank",
    "completion": "blank",
    "fill": "blank",
    "填空题": "blank",
    "填空": "blank",
    "2": "blank",
}

_TRUE_TOKENS = frozenset({"true", "t", "对", "正确", "是", "√", "✓", "yes", "y", "1", "right"})
_FALSE_TOKENS = frozenset({"false", "f", "错", "错误", "否", "×", "✗", "✕", "no", "n", "0", "wrong"})

_PREFIX_PATTERNS = (
    re.compile(r"^\s*第\s*\d+\s*题\s*[\.、．\)）:：\-]?\s*"),
    re.compile(r"^\s*第?\s*\d+\s*[\.、．\)）:：\-]\s*"),
    re.compile(r"^\s*[\(\[（【]\s*\d+\s*[\)\]）】]\s*"),
    re.compile(r"^\s*[\(\[（【]\s*(?:单选题?|多选题?|判断题?|填空题?|选择题?|[\d.]+分)\s*[\)\]）】]\s*"),
    re.compile(r"^\s*(?:单选题?|多选题?|判断题?|填空题?)\s*[:：]\s*"),
)
_OPTION_PREFIX_RE = re.compile(r"^\s*[\(（\[]?\s*([A-Ha-h])\s*[\)）\]\.、．:：]?\s+")
_PUNCT_RE = re.compile(r"[^\w\u4e00-\u9fff]+")
_MULTI_SEP_RE = re.compile(r"\s*(?:###|---|##|\|\||\n|#|；|;)\s*")

SCHEMA = """
CREATE TABLE IF NOT EXISTS questions (
    id TEXT PRIMARY KEY,
    course_key TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL CHECK(kind IN ('single', 'multiple', 'judge', 'blank')),
    stem TEXT NOT NULL,
    stem_norm TEXT NOT NULL,
    options TEXT NOT NULL DEFAULT '[]',
    answer TEXT NOT NULL DEFAULT '[]',
    explanation TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT 'manual',
    status TEXT NOT NULL DEFAULT 'pending' CHECK(status IN ('draft', 'pending', 'verified', 'disputed')),
    tags TEXT NOT NULL DEFAULT '[]',
    enabled INTEGER NOT NULL DEFAULT 1,
    deleted INTEGER NOT NULL DEFAULT 0,
    hit_count INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_qb_kind_norm ON questions(kind, stem_norm);
CREATE INDEX IF NOT EXISTS idx_qb_course ON questions(course_key, kind);
CREATE INDEX IF NOT EXISTS idx_qb_updated ON questions(updated_at DESC);

CREATE TABLE IF NOT EXISTS quiz_bank_events (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL DEFAULT '',
    course_name TEXT NOT NULL DEFAULT '',
    chapter TEXT NOT NULL DEFAULT '',
    question_number INTEGER NOT NULL DEFAULT 0,
    kind TEXT NOT NULL DEFAULT '',
    stem TEXT NOT NULL DEFAULT '',
    options TEXT NOT NULL DEFAULT '[]',
    match_level TEXT NOT NULL DEFAULT 'miss',
    source TEXT NOT NULL DEFAULT 'miss',
    similarity REAL NOT NULL DEFAULT 0.0,
    bank_question_id TEXT,
    bank_answer TEXT NOT NULL DEFAULT '[]',
    ai_answer TEXT NOT NULL DEFAULT '[]',
    conflict INTEGER NOT NULL DEFAULT 0,
    adopted_source TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_qbe_task ON quiz_bank_events(task_id, created_at);
CREATE INDEX IF NOT EXISTS idx_qbe_level ON quiz_bank_events(match_level, created_at DESC);
"""


def normalize_kind(raw: Any) -> str | None:
    if raw is None:
        return None
    text = unicode_normalize("NFKC", str(raw)).strip().casefold()
    return _KIND_ALIASES.get(text)


def normalize_stem(text: str) -> str:
    if not text:
        return ""
    s = unicode_normalize("NFKC", str(text)).strip()
    changed = True
    while changed:
        changed = False
        for pat in _PREFIX_PATTERNS:
            nxt = pat.sub("", s, count=1)
            if nxt != s:
                s = nxt.strip()
                changed = True
    # Also strip trailing score markers like "(2.0分)"
    s = re.sub(r"\s*[\(（]\s*\d+(?:\.\d+)?\s*分\s*[\)）]\s*$", "", s)
    s = _PUNCT_RE.sub(" ", s.casefold())
    s = " ".join(s.split())
    # Collapse spaces adjacent to CJK characters so OCR/WebView word splits match cleanly
    return re.sub(r"(?<=[\u4e00-\u9fff])\s+|\s+(?=[\u4e00-\u9fff])", "", s)


def normalize_option_text(text: str) -> str:
    if not text:
        return ""
    s = unicode_normalize("NFKC", str(text)).strip()
    s = _OPTION_PREFIX_RE.sub("", s, count=1)
    s = _PUNCT_RE.sub(" ", s.casefold())
    s = " ".join(s.split())
    # Collapse spaces adjacent to CJK characters so OCR/WebView word splits match cleanly
    return re.sub(r"(?<=[\u4e00-\u9fff])\s+|\s+(?=[\u4e00-\u9fff])", "", s)


def normalize_judge_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            return None
        return normalize_judge_bool(value[0])
    token = unicode_normalize("NFKC", str(value)).strip().casefold()
    if token in _TRUE_TOKENS:
        return True
    if token in _FALSE_TOKENS:
        return False
    return None


def _bigrams(text: str) -> set[str]:
    compact = text.replace(" ", "")
    if len(compact) < 2:
        return {compact} if compact else set()
    return {compact[i:i + 2] for i in range(len(compact) - 1)}


def stem_similarity(a_norm: str, b_norm: str) -> float:
    if not a_norm or not b_norm:
        return 0.0
    if a_norm == b_norm:
        return 1.0
    la, lb = len(a_norm), len(b_norm)
    if min(la, lb) / max(la, lb) < 0.65:
        return 0.0
    ga, gb = _bigrams(a_norm), _bigrams(b_norm)
    if ga and gb:
        jaccard = len(ga & gb) / len(ga | gb)
        if jaccard < 0.45:
            return 0.0
    return SequenceMatcher(None, a_norm, b_norm, autojunk=False).ratio()


def parse_options_field(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(item).strip() for item in raw if str(item).strip()]
    if isinstance(raw, dict):
        items = []
        for k in sorted(raw.keys()):
            val = str(raw[k]).strip()
            if val:
                items.append(f"{k}. {val}" if not _OPTION_PREFIX_RE.match(val) else val)
        return items
    text = str(raw).strip()
    if not text:
        return []
    if text.startswith("[") or text.startswith("{"):
        try:
            return parse_options_field(json.loads(text))
        except ValueError:
            pass
    parts = [p.strip() for p in re.split(r"\r?\n|###|\|\|", text) if p.strip()]
    return parts


def parse_answer_field(raw: Any, kind: str) -> list[str]:
    """Normalize answers into a clean list[str] for storage and matching."""
    if raw is None:
        return []
    if kind == "judge":
        b = normalize_judge_bool(raw)
        if b is not None:
            return ["对" if b else "错"]
        if isinstance(raw, (list, tuple)):
            return [str(x).strip() for x in raw if str(x).strip()]
        text = str(raw).strip()
        return [text] if text else []

    if isinstance(raw, (list, tuple)):
        items = [str(x).strip() for x in raw if str(x).strip()]
    else:
        text = unicode_normalize("NFKC", str(raw)).strip()
        if not text:
            return []
        if text.startswith("["):
            try:
                loaded = json.loads(text)
                if isinstance(loaded, list):
                    return parse_answer_field(loaded, kind)
            except ValueError:
                pass
        if kind == "single":
            items = [text]
        elif kind == "multiple":
            if re.fullmatch(r"[A-Ha-h]{2,8}", text):
                items = list(text.upper())
            elif re.fullmatch(r"[A-Ha-h](?:[\s,、，;；|]+[A-Ha-h])+", text):
                items = [tok.upper() for tok in re.findall(r"[A-Ha-h]", text)]
            else:
                items = [p.strip() for p in _MULTI_SEP_RE.split(text) if p.strip()]
        else:  # blank
            items = [p.strip() for p in _MULTI_SEP_RE.split(text) if p.strip()]
    if kind in {"single", "multiple"}:
        # Preserve order while deduplicating
        seen = set()
        deduped = []
        for item in items:
            val = item.upper() if re.fullmatch(r"[A-Ha-h]", item) else item
            key = val.casefold()
            if key not in seen:
                seen.add(key)
                deduped.append(val)
        return deduped
    return items


def _strip_option_letter_and_text(raw: str, fallback_letter: str) -> tuple[str, str]:
    s = unicode_normalize("NFKC", str(raw)).strip()
    m = _OPTION_PREFIX_RE.match(s)
    if m:
        return m.group(1).upper(), s[m.end():].strip()
    if re.fullmatch(r"[A-Ha-h]", s):
        return s.upper(), ""
    return fallback_letter, s


def resolve_answer_for_live_options(
    kind: str,
    bank_answer: Sequence[str],
    bank_options: Sequence[str],
    live_options: Sequence[str],
    available_letters: Sequence[str] = (),
    expected_blanks: int = 0,
) -> tuple[tuple[str, ...] | None, str]:
    """Resolve stored/OCS answer into live quiz letters (or blank strings).

    Handles shuffled option order by matching option text when available.
    Returns `(resolved_tuple, error_reason)`.
    """
    answers = [str(a).strip() for a in bank_answer if str(a).strip()]
    if not answers:
        return None, "题库答案为空"

    if kind == "blank":
        if expected_blanks > 0 and len(answers) != expected_blanks:
            return None, f"题库填空答案数量（{len(answers)}）与空格数（{expected_blanks}）不符"
        return tuple(answers), ""

    letters = tuple(str(x).strip().upper() for x in available_letters if str(x).strip())
    if not letters and live_options:
        letters = tuple(
            _strip_option_letter_and_text(opt, "ABCDEFGH"[i])[0]
            for i, opt in enumerate(live_options[:8])
        )
    if len(letters) < 2:
        return None, "当前题目未读取到足够选项"

    live_map: dict[str, str] = {}
    for i, opt in enumerate(live_options[: len(letters)]):
        lt, body = _strip_option_letter_and_text(opt, letters[i])
        live_map[lt] = normalize_option_text(body)

    if kind == "judge":
        if len(letters) != 2:
            return None, "判断题选项数量不为 2"
        judge_bool = normalize_judge_bool(answers[0]) if len(answers) == 1 else None
        if judge_bool is not None:
            for lt in letters:
                opt_bool = normalize_judge_bool(live_map.get(lt, ""))
                if opt_bool is judge_bool:
                    return (lt,), ""
            # Fallback to conventional A=对 / B=错 when live options are bare letters
            if not any(live_map.values()):
                return (letters[0] if judge_bool else letters[1],), ""
            return None, "无法将判断题真假值映射到界面选项"
        if len(answers) == 1 and answers[0].upper() in letters:
            return (answers[0].upper(),), ""
        return None, "题库判断题答案格式无法解析"

    # single / multiple
    # Build bank option lookup if stored
    bank_opt_by_letter: dict[str, str] = {}
    bank_opt_norms: set[str] = set()
    for i, opt in enumerate(bank_options[:8]):
        lt, body = _strip_option_letter_and_text(opt, "ABCDEFGH"[i])
        norm = normalize_option_text(body)
        if norm:
            bank_opt_by_letter[lt] = norm
            bank_opt_norms.add(norm)

    live_norms = {v for v in live_map.values() if v}

    # If both bank and live expose option texts, verify option sets match (order-independent)
    if bank_opt_norms and live_norms and len(bank_opt_norms) >= 2 and len(live_norms) >= 2:
        matched_opts = 0
        for bn in bank_opt_norms:
            if any(bn == ln or stem_similarity(bn, ln) >= 0.88 for ln in live_norms):
                matched_opts += 1
        if matched_opts < min(len(bank_opt_norms), len(live_norms)):
            return None, "题库选项集合与界面选项不一致"

    def _match_text_to_letter(target_norm: str) -> str | None:
        if not target_norm:
            return None
        exact = [lt for lt, ln in live_map.items() if ln and ln == target_norm]
        if len(exact) == 1:
            return exact[0]
        scored = [
            (stem_similarity(target_norm, ln), lt)
            for lt, ln in live_map.items()
            if ln
        ]
        scored.sort(reverse=True)
        if scored and scored[0][0] >= 0.88:
            if len(scored) == 1 or scored[0][0] - scored[1][0] >= 0.05:
                return scored[0][1]
        return None

    resolved_letters: list[str] = []
    for ans in answers:
        upper = ans.upper()
        if re.fullmatch(r"[A-H]", upper):
            if upper in bank_opt_by_letter and live_norms:
                mapped = _match_text_to_letter(bank_opt_by_letter[upper])
                if mapped is None:
                    return None, f"题库选项 {upper} 无法映射到当前界面选项"
                resolved_letters.append(mapped)
            elif upper in letters:
                resolved_letters.append(upper)
            else:
                return None, f"题库答案字母 {upper} 超出当前选项范围"
        else:
            # Answer is option text (typical OCS / text-based question bank)
            target_norm = normalize_option_text(ans)
            mapped = _match_text_to_letter(target_norm)
            if mapped is None:
                return None, f"题库答案「{ans[:20]}」未能匹配当前界面选项"
            resolved_letters.append(mapped)

    unique = tuple(dict.fromkeys(resolved_letters))
    if not unique:
        return None, "未能映射出有效选项"
    if kind == "single" and len(unique) != 1:
        return None, "单选题映射结果不唯一"
    return unique, ""


@dataclass(frozen=True)
class BankMatch:
    matched: bool
    level: str  # "exact" | "fuzzy" | "ocs" | "miss"
    source: str  # "local_bank" | "ocs" | "miss"
    similarity: float = 0.0
    answer: tuple[str, ...] = ()
    raw_answer: tuple[str, ...] = ()
    explanation: str = ""
    question_id: str | None = None
    conflict: bool = False
    candidates: tuple[dict, ...] = ()
    detail: str = ""


class QuestionBankStore:
    """SQLite-backed local user question bank with fast exact & fuzzy search."""

    def __init__(self, path: Path | str | None = None):
        if path is None:
            self.path = RUNTIME / "question_bank.sqlite3"
        else:
            p = Path(path)
            self.path = p / "question_bank.sqlite3" if p.is_dir() or p.suffix == "" else p
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as db, db:
            db.executescript(SCHEMA)

    def _connect(self):
        db = connect(self.path, timeout=5)
        db.execute("PRAGMA busy_timeout = 5000")
        db.execute("PRAGMA journal_mode = WAL")
        db.row_factory = Row
        return db

    @staticmethod
    def _row_to_dict(row: Row) -> dict:
        data = dict(row)
        for key in ("options", "answer", "tags"):
            try:
                data[key] = json.loads(data[key]) if isinstance(data[key], str) else (data[key] or [])
            except ValueError:
                data[key] = []
        data["enabled"] = bool(data.get("enabled", 1))
        data["deleted"] = bool(data.get("deleted", 0))
        return data

    def add(
        self,
        *,
        stem: str,
        kind: str,
        answer: Any,
        options: Any = (),
        explanation: str = "",
        source: str = "manual",
        status: str = "pending",
        course_key: str = "",
        tags: Sequence[str] = (),
        enabled: bool = True,
        question_id: str | None = None,
    ) -> dict:
        norm_kind = normalize_kind(kind)
        if norm_kind not in KINDS:
            raise ValueError(f"不支持的题型：{kind!r}")
        clean_stem = str(stem or "").strip()
        stem_norm = normalize_stem(clean_stem)
        if not stem_norm:
            raise ValueError("题干不能为空")
        parsed_opts = parse_options_field(options)
        parsed_ans = parse_answer_field(answer, norm_kind)
        if not parsed_ans:
            raise ValueError("答案不能为空")
        if status not in STATUSES:
            status = "pending"
        now = time()
        qid = question_id or f"qb_{uuid4().hex[:12]}"
        clean_tags = [str(t).strip() for t in (tags or ()) if str(t).strip()]
        with closing(self._connect()) as db, db:
            db.execute(
                """INSERT INTO questions
                   (id, course_key, kind, stem, stem_norm, options, answer, explanation,
                    source, status, tags, enabled, deleted, hit_count, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?, ?)""",
                (
                    qid,
                    str(course_key or "").strip(),
                    norm_kind,
                    clean_stem,
                    stem_norm,
                    json.dumps(parsed_opts, ensure_ascii=False),
                    json.dumps(parsed_ans, ensure_ascii=False),
                    str(explanation or "").strip(),
                    str(source or "manual").strip() or "manual",
                    status,
                    json.dumps(clean_tags, ensure_ascii=False),
                    1 if enabled else 0,
                    now,
                    now,
                ),
            )
            row = db.execute("SELECT * FROM questions WHERE id=?", (qid,)).fetchone()
        return self._row_to_dict(row)

    def get(self, question_id: str) -> dict | None:
        with closing(self._connect()) as db:
            row = db.execute("SELECT * FROM questions WHERE id=?", (question_id,)).fetchone()
        return self._row_to_dict(row) if row else None

    def update(self, question_id: str, **fields) -> dict | None:
        current = self.get(question_id)
        if current is None:
            return None
        kind = normalize_kind(fields.get("kind", current["kind"]))
        if kind not in KINDS:
            raise ValueError(f"不支持的题型：{fields.get('kind')!r}")
        stem = str(fields.get("stem", current["stem"]) or "").strip()
        stem_norm = normalize_stem(stem)
        if not stem_norm:
            raise ValueError("题干不能为空")
        options = parse_options_field(fields.get("options", current["options"]))
        answer = parse_answer_field(fields.get("answer", current["answer"]), kind)
        if not answer:
            raise ValueError("答案不能为空")
        status = fields.get("status", current["status"])
        if status not in STATUSES:
            raise ValueError(f"不支持的状态：{status!r}")
        tags = fields.get("tags", current["tags"])
        clean_tags = [str(t).strip() for t in (tags or ()) if str(t).strip()]
        enabled = bool(fields.get("enabled", current["enabled"]))
        now = time()
        with closing(self._connect()) as db, db:
            db.execute(
                """UPDATE questions
                   SET course_key=?, kind=?, stem=?, stem_norm=?, options=?, answer=?,
                       explanation=?, source=?, status=?, tags=?, enabled=?, updated_at=?
                   WHERE id=?""",
                (
                    str(fields.get("course_key", current["course_key"]) or "").strip(),
                    kind,
                    stem,
                    stem_norm,
                    json.dumps(options, ensure_ascii=False),
                    json.dumps(answer, ensure_ascii=False),
                    str(fields.get("explanation", current["explanation"]) or "").strip(),
                    str(fields.get("source", current["source"]) or "manual").strip(),
                    status,
                    json.dumps(clean_tags, ensure_ascii=False),
                    1 if enabled else 0,
                    now,
                    question_id,
                ),
            )
            row = db.execute("SELECT * FROM questions WHERE id=?", (question_id,)).fetchone()
        return self._row_to_dict(row) if row else None

    def soft_delete(self, question_id: str) -> bool:
        with closing(self._connect()) as db, db:
            changed = db.execute(
                "UPDATE questions SET deleted=1, enabled=0, updated_at=? WHERE id=? AND deleted=0",
                (time(), question_id),
            ).rowcount
        return bool(changed)

    def restore(self, question_id: str) -> bool:
        with closing(self._connect()) as db, db:
            changed = db.execute(
                "UPDATE questions SET deleted=0, enabled=1, updated_at=? WHERE id=? AND deleted=1",
                (time(), question_id),
            ).rowcount
        return bool(changed)

    def set_enabled(self, question_id: str, enabled: bool) -> bool:
        with closing(self._connect()) as db, db:
            changed = db.execute(
                "UPDATE questions SET enabled=?, updated_at=? WHERE id=? AND deleted=0",
                (1 if enabled else 0, time(), question_id),
            ).rowcount
        return bool(changed)

    def set_status(self, question_id: str, status: str) -> bool:
        if status not in STATUSES:
            raise ValueError(f"不支持的状态：{status!r}")
        with closing(self._connect()) as db, db:
            changed = db.execute(
                "UPDATE questions SET status=?, updated_at=? WHERE id=? AND deleted=0",
                (status, time(), question_id),
            ).rowcount
        return bool(changed)

    def list_questions(
        self,
        *,
        course_key: str | None = None,
        kind: str | None = None,
        status: str | None = None,
        source: str | None = None,
        keyword: str = "",
        include_disabled: bool = True,
        include_deleted: bool = False,
        limit: int = 500,
    ) -> list[dict]:
        clauses = []
        params: list[Any] = []
        if not include_deleted:
            clauses.append("deleted = 0")
        if not include_disabled:
            clauses.append("enabled = 1")
        if course_key is not None and course_key != "":
            clauses.append("course_key = ?")
            params.append(course_key)
        if kind:
            norm_k = normalize_kind(kind) or kind
            clauses.append("kind = ?")
            params.append(norm_k)
        if status:
            clauses.append("status = ?")
            params.append(status)
        if source:
            clauses.append("source = ?")
            params.append(source)
        if keyword.strip():
            kw = f"%{keyword.strip()}%"
            clauses.append("(stem LIKE ? OR explanation LIKE ? OR tags LIKE ?)")
            params.extend((kw, kw, kw))
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, int(limit)))
        with closing(self._connect()) as db:
            rows = db.execute(
                f"SELECT * FROM questions {where} ORDER BY updated_at DESC LIMIT ?",
                params,
            ).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def _matching_questions(
        self,
        kind: str,
        stem_norm: str,
        threshold: float,
        *,
        enabled_only: bool,
    ) -> tuple[str, list[tuple[dict, float]]]:
        """Prefer exact matches. Duplicate checks also include disabled entries."""
        filters = "kind=? AND deleted=0"
        if enabled_only:
            filters += " AND enabled=1"

        with closing(self._connect()) as db:
            exact = db.execute(
                f"SELECT * FROM questions WHERE {filters} AND stem_norm=?",
                (kind, stem_norm),
            )
            matches = [(self._row_to_dict(row), 1.0) for row in exact]
            if matches:
                return "exact", matches

            # Stream candidates so memory scales with matches, not bank size.
            for row in db.execute(f"SELECT * FROM questions WHERE {filters}", (kind,)):
                similarity = stem_similarity(stem_norm, row["stem_norm"])
                if similarity >= threshold:
                    matches.append((self._row_to_dict(row), similarity))
            return "fuzzy", matches

    def find_duplicates(
        self, stem: str, kind: str, *, threshold: float = DEFAULT_SIMILARITY_THRESHOLD
    ) -> list[tuple[dict, float]]:
        norm_kind = normalize_kind(kind)
        target = normalize_stem(stem)
        if not norm_kind or not target:
            return []
        _, found = self._matching_questions(norm_kind, target, threshold, enabled_only=False)
        found.sort(key=lambda pair: pair[1], reverse=True)
        return found

    def _increment_hit(self, question_id: str) -> None:
        with closing(self._connect()) as db, db:
            db.execute("UPDATE questions SET hit_count = hit_count + 1 WHERE id=?", (question_id,))

    def match_local(
        self,
        *,
        stem: str,
        kind: str,
        live_options: Sequence[str] = (),
        available_letters: Sequence[str] = (),
        expected_blanks: int = 0,
        course_key: str = "",
        threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ) -> BankMatch:
        norm_kind = normalize_kind(kind)
        stem_norm = normalize_stem(stem)
        if norm_kind not in KINDS or not stem_norm:
            return BankMatch(False, "miss", "miss", detail="题干或题型不可匹配")

        level, matched_pairs = self._matching_questions(norm_kind, stem_norm, threshold, enabled_only=True)
        if not matched_pairs:
            return BankMatch(False, "miss", "miss", detail="本地题库未命中")

        course_clean = str(course_key or "").strip()

        def rank_key(pair: tuple[dict, float]):
            doc, sim = pair
            same_course = 1 if (course_clean and doc["course_key"] == course_clean) else 0
            verified = 1 if doc["status"] == "verified" else (0 if doc["status"] != "disputed" else -1)
            return (same_course, verified, sim, doc["updated_at"])

        matched_pairs.sort(key=rank_key, reverse=True)

        # Resolve each candidate against live options and detect multi-answer conflicts
        resolved_entries: list[tuple[dict, float, tuple[str, ...]]] = []
        last_err = ""
        stem_only = not live_options and not available_letters
        for doc, sim in matched_pairs:
            if stem_only and norm_kind != "blank":
                resolved, err = tuple(doc["answer"]), ""
            else:
                resolved, err = resolve_answer_for_live_options(
                    norm_kind,
                    doc["answer"],
                    doc["options"],
                    live_options,
                    available_letters=available_letters,
                    expected_blanks=expected_blanks,
                )
            if resolved is not None:
                resolved_entries.append((doc, sim, resolved))
            elif not last_err:
                last_err = err

        if not resolved_entries:
            return BankMatch(False, "miss", "miss", detail=last_err or "题库候选未能映射到当前选项")

        best_doc, best_sim, best_resolved = resolved_entries[0]
        distinct_answers = {entry[2] for entry in resolved_entries}
        conflict = len(distinct_answers) > 1 or best_doc["status"] == "disputed"
        self._increment_hit(best_doc["id"])
        return BankMatch(
            matched=True,
            level=level,
            source="local_bank",
            similarity=best_sim,
            answer=best_resolved,
            raw_answer=tuple(best_doc["answer"]),
            explanation=best_doc["explanation"],
            question_id=best_doc["id"],
            conflict=conflict,
            candidates=tuple(entry[0] for entry in resolved_entries),
            detail="存在多条不同答案" if conflict else "",
        )

    def record_event(
        self,
        *,
        task_id: str = "",
        course_name: str = "",
        chapter: str = "",
        question_number: int = 0,
        kind: str = "",
        stem: str = "",
        options: Sequence[str] = (),
        match_level: str = "miss",
        source: str = "miss",
        similarity: float = 0.0,
        bank_question_id: str | None = None,
        bank_answer: Sequence[str] = (),
        ai_answer: Sequence[str] = (),
        conflict: bool = False,
        adopted_source: str = "",
    ) -> str:
        eid = f"qbe_{uuid4().hex[:12]}"
        with closing(self._connect()) as db, db:
            db.execute(
                """INSERT INTO quiz_bank_events
                   (id, task_id, course_name, chapter, question_number, kind, stem, options,
                    match_level, source, similarity, bank_question_id, bank_answer, ai_answer,
                    conflict, adopted_source, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    eid,
                    str(task_id or ""),
                    str(course_name or ""),
                    str(chapter or ""),
                    int(question_number or 0),
                    normalize_kind(kind) or str(kind or ""),
                    str(stem or ""),
                    json.dumps(list(options or ()), ensure_ascii=False),
                    str(match_level or "miss"),
                    str(source or "miss"),
                    round(float(similarity or 0.0), 4),
                    bank_question_id,
                    json.dumps(list(bank_answer or ()), ensure_ascii=False),
                    json.dumps(list(ai_answer or ()), ensure_ascii=False),
                    1 if conflict else 0,
                    str(adopted_source or ""),
                    time(),
                ),
            )
        return eid

    def recent_missed(self, *, limit: int = 100) -> list[dict]:
        with closing(self._connect()) as db:
            rows = db.execute(
                """SELECT * FROM quiz_bank_events
                   WHERE match_level = 'miss' AND stem != ''
                   ORDER BY created_at DESC LIMIT ?""",
                (max(1, int(limit)),),
            ).fetchall()
        seen = set()
        result = []
        for row in rows:
            item = dict(row)
            key = (item["kind"], normalize_stem(item["stem"]))
            if not key[1] or key in seen:
                continue
            seen.add(key)
            for col in ("options", "bank_answer", "ai_answer"):
                try:
                    item[col] = json.loads(item[col]) if isinstance(item[col], str) else []
                except ValueError:
                    item[col] = []
            result.append(item)
        return result

    def task_bank_summary(self, task_ids: Sequence[str] | None = None) -> dict[str, int]:
        ids = list(dict.fromkeys(task_id for task_id in task_ids or () if task_id))
        where = ""
        if task_ids is not None:
            placeholders = ",".join("?" for _ in ids)
            where = f"WHERE task_id IN ({placeholders})" if ids else "WHERE 0"

        # Misses take precedence over source. Fuzzy hits are a subset of local hits.
        with closing(self._connect()) as db:
            row = db.execute(
                f"""SELECT count(*) AS total,
                           count(*) FILTER (WHERE match_level != 'miss' AND source != 'ocs') AS local_hits,
                           count(*) FILTER (WHERE match_level != 'miss' AND source = 'ocs') AS ocs_hits,
                           count(*) FILTER (WHERE match_level = 'fuzzy' AND source != 'ocs') AS fuzzy_hits,
                           count(*) FILTER (WHERE conflict != 0) AS conflicts,
                           count(*) FILTER (WHERE match_level = 'miss') AS misses
                    FROM quiz_bank_events {where}""",
                ids,
            ).fetchone()
        return dict(row)

    def stats(self) -> dict[str, Any]:
        with closing(self._connect()) as db:
            q_row = db.execute(
                """SELECT count(*) AS total,
                          sum(CASE WHEN enabled=1 THEN 1 ELSE 0 END) AS enabled,
                          sum(CASE WHEN status='verified' THEN 1 ELSE 0 END) AS verified,
                          sum(CASE WHEN status='disputed' THEN 1 ELSE 0 END) AS disputed,
                          coalesce(sum(hit_count), 0) AS hit_sum
                   FROM questions WHERE deleted=0"""
            ).fetchone()
        ev = self.task_bank_summary(None)
        total_events = ev["total"]
        hits = ev["local_hits"] + ev["ocs_hits"]
        return {
            "total": int(q_row["total"] or 0),
            "enabled": int(q_row["enabled"] or 0),
            "verified": int(q_row["verified"] or 0),
            "disputed": int(q_row["disputed"] or 0),
            "hit_sum": int(q_row["hit_sum"] or 0),
            "events_total": total_events,
            "local_hits": ev["local_hits"],
            "ocs_hits": ev["ocs_hits"],
            "misses": ev["misses"],
            "conflicts": ev["conflicts"],
            "hit_rate": round(hits / total_events, 4) if total_events else 0.0,
        }

    # ── Import / Export (CSV, MaaCourse JSON, OCS JSON/JSONL) ────────────
    @staticmethod
    def _read_text_auto(path: Path) -> str:
        raw = path.read_bytes()
        for enc in ("utf-8-sig", "utf-8", "gb18030"):
            try:
                return raw.decode(enc)
            except UnicodeDecodeError:
                continue
        return raw.decode("utf-8", errors="replace")

    @classmethod
    def _normalize_import_row(cls, row: dict, row_no: int) -> tuple[dict | None, str | None]:
        def pick(*keys):
            for k in keys:
                if k in row and row[k] not in (None, ""):
                    return row[k]
                # Case-insensitive lookup for CSV headers
                kl = k.casefold()
                for rk, rv in row.items():
                    if str(rk).strip().casefold() == kl and rv not in (None, ""):
                        return rv
            return None

        stem = pick("stem", "question", "title", "q", "题干", "题目")
        if not stem or not normalize_stem(str(stem)):
            return None, f"第 {row_no} 条：缺少有效题干"

        raw_ans = pick("answer", "answers", "ans", "da", "答案", "参考答案")
        raw_opts = pick("options", "choices", "选项")
        if raw_opts is None:
            # Support CSV columns A, B, C, D, E, F...
            letter_opts = []
            for lt in "ABCDEFGH":
                val = pick(lt, f"选项{lt}", f"option_{lt}")
                if val is not None:
                    letter_opts.append(f"{lt}. {str(val).strip()}")
            if letter_opts:
                raw_opts = letter_opts
        parsed_opts = parse_options_field(raw_opts)

        raw_kind = pick("kind", "type", "question_type", "题型")
        kind = normalize_kind(raw_kind)
        if kind is None:
            # Smart inference when OCS export omits `type`
            if normalize_judge_bool(raw_ans) is not None and len(parsed_opts) <= 2:
                kind = "judge"
            elif isinstance(raw_ans, list) and len(raw_ans) > 1:
                kind = "multiple" if parsed_opts else "blank"
            elif isinstance(raw_ans, str) and re.fullmatch(r"[A-Ha-h]{2,8}", raw_ans.strip()):
                kind = "multiple"
            elif isinstance(raw_ans, str) and "#" in raw_ans:
                kind = "multiple" if parsed_opts else "blank"
            elif parsed_opts:
                kind = "single"
            else:
                kind = "blank"

        parsed_ans = parse_answer_field(raw_ans, kind)
        if not parsed_ans:
            return None, f"第 {row_no} 条：缺少有效答案"

        raw_tags = pick("tags", "标签")
        if isinstance(raw_tags, list):
            tags = [str(t).strip() for t in raw_tags if str(t).strip()]
        elif isinstance(raw_tags, str):
            tags = [t.strip() for t in re.split(r"[,，;；|]", raw_tags) if t.strip()]
        else:
            tags = []

        status = str(pick("status", "状态") or "pending").strip().casefold()
        if status not in STATUSES:
            status = "pending"

        return {
            "stem": str(stem).strip(),
            "kind": kind,
            "options": parsed_opts,
            "answer": parsed_ans,
            "explanation": str(pick("explanation", "analysis", "解析") or "").strip(),
            "source": str(pick("source", "来源") or "import").strip() or "import",
            "status": status,
            "course_key": str(pick("course_key", "course", "课程") or "").strip(),
            "tags": tags,
        }, None

    @classmethod
    def parse_import_file(cls, path: Path | str) -> tuple[list[dict], list[str]]:
        file_path = Path(path)
        text = cls._read_text_auto(file_path)
        suffix = file_path.suffix.casefold()
        raw_rows: list[dict] = []
        errors: list[str] = []

        if suffix == ".csv":
            reader = csv.DictReader(text.splitlines())
            for row in reader:
                if any(v and str(v).strip() for v in row.values()):
                    raw_rows.append(dict(row))
        elif suffix == ".jsonl":
            for idx, line in enumerate(text.splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        raw_rows.append(obj)
                    else:
                        errors.append(f"第 {idx} 行：不是 JSON 对象")
                except ValueError as err:
                    errors.append(f"第 {idx} 行：JSON 解析失败（{err}）")
        else:
            try:
                loaded = json.loads(text)
            except ValueError as err:
                return [], [f"JSON 文件格式错误：{err}"]
            if isinstance(loaded, list):
                raw_rows = [r for r in loaded if isinstance(r, dict)]
            elif isinstance(loaded, dict):
                for key in ("questions", "data", "items", "records"):
                    if isinstance(loaded.get(key), list):
                        raw_rows = [r for r in loaded[key] if isinstance(r, dict)]
                        break
                else:
                    if any(k in loaded for k in ("stem", "question", "title", "题干")):
                        raw_rows = [loaded]
                    else:
                        return [], ["JSON 顶层需为数组或包含 questions / data 列表"]
            else:
                return [], ["不支持的 JSON 结构"]

        parsed: list[dict] = []
        for idx, row in enumerate(raw_rows, 1):
            item, err = cls._normalize_import_row(row, idx)
            if err:
                errors.append(err)
            elif item is not None:
                parsed.append(item)
        return parsed, errors

    def import_records(self, records: Sequence[dict], *, duplicate_policy: str = "skip") -> dict[str, int]:
        """Bulk-import parsed records in one transaction.

        duplicate_policy: 'skip' | 'update' | 'keep'
        """
        added = updated = skipped = 0
        now = time()
        with closing(self._connect()) as db, db:
            # Serialize duplicate checks with inserts, including concurrent imports.
            db.execute("BEGIN IMMEDIATE")
            for rec in records:
                kind = normalize_kind(rec["kind"])
                stem_norm = normalize_stem(rec["stem"])
                if not kind or not stem_norm:
                    skipped += 1
                    continue
                existing = None
                if duplicate_policy != "keep":
                    existing = db.execute(
                        """SELECT id FROM questions
                           WHERE kind=? AND stem_norm=? AND deleted=0
                           ORDER BY rowid DESC LIMIT 1""",
                        (kind, stem_norm),
                    ).fetchone()
                    if existing and duplicate_policy != "update":
                        skipped += 1
                        continue

                opts_json = json.dumps(parse_options_field(rec.get("options")), ensure_ascii=False)
                ans_json = json.dumps(parse_answer_field(rec.get("answer"), kind), ensure_ascii=False)
                tags_json = json.dumps(list(rec.get("tags") or ()), ensure_ascii=False)
                status = rec.get("status") if rec.get("status") in STATUSES else "pending"
                if existing:
                    db.execute(
                        """UPDATE questions SET stem=?, options=?, answer=?, explanation=?,
                           source=?, status=?, course_key=?, tags=?, updated_at=? WHERE id=?""",
                        (
                            rec["stem"], opts_json, ans_json, rec.get("explanation", ""),
                            rec.get("source", "import"), status, rec.get("course_key", ""),
                            tags_json, now, existing["id"],
                        ),
                    )
                    updated += 1
                    continue

                qid = f"qb_{uuid4().hex[:12]}"
                db.execute(
                    """INSERT INTO questions
                       (id, course_key, kind, stem, stem_norm, options, answer, explanation,
                        source, status, tags, enabled, deleted, hit_count, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 0, 0, ?, ?)""",
                    (
                        qid, rec.get("course_key", ""), kind, rec["stem"], stem_norm,
                        opts_json, ans_json, rec.get("explanation", ""),
                        rec.get("source", "import"), status, tags_json, now, now,
                    ),
                )
                added += 1
        return {"added": added, "updated": updated, "skipped": skipped}

    def export_json(self, path: Path | str, *, ocs_format: bool = False) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        rows = self.list_questions(include_disabled=True, include_deleted=False, limit=100000)
        if ocs_format:
            payload = [
                {
                    "title": r["stem"],
                    "type": OCS_TYPE_MAP.get(r["kind"], r["kind"]),
                    "options": "\n".join(r["options"]),
                    "answer": "#".join(r["answer"]),
                    "analysis": r["explanation"],
                }
                for r in rows
            ]
        else:
            payload = {"version": 1, "questions": rows}
        target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return target

    def export_csv(self, path: Path | str) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        rows = self.list_questions(include_disabled=True, include_deleted=False, limit=100000)
        with target.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["题型", "题干", "选项", "答案", "解析", "来源", "状态", "课程", "标签"])
            for r in rows:
                writer.writerow([
                    KIND_LABELS.get(r["kind"], r["kind"]),
                    r["stem"],
                    "\n".join(r["options"]),
                    "#".join(r["answer"]),
                    r["explanation"],
                    r["source"],
                    r["status"],
                    r["course_key"],
                    ",".join(r["tags"]),
                ])
        return target


# ── OCS (Online Course Script) answererWrappers HTTP Adapter ─────────────

def validate_ocs_wrappers(raw: Any) -> list[dict]:
    """Validate OCS `answererWrappers` JSON string or list/dict."""
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        try:
            data = json.loads(text)
        except ValueError as err:
            raise CourseError(f"OCS 题库配置 JSON 格式无效：{err}") from err
    else:
        data = raw
    if isinstance(data, dict):
        if "wrappers" in data and isinstance(data["wrappers"], list):
            items = data["wrappers"]
        elif "answererWrappers" in data and isinstance(data["answererWrappers"], list):
            items = data["answererWrappers"]
        else:
            items = [data]
    elif isinstance(data, list):
        items = data
    else:
        raise CourseError("OCS 题库配置必须为 JSON 数组或对象")

    cleaned: list[dict] = []
    for idx, item in enumerate(items, 1):
        if not isinstance(item, dict):
            raise CourseError(f"OCS 配置第 {idx} 项必须为对象")
        url = str(item.get("url") or "").strip()
        if not re.fullmatch(r"https?://[^\s]{1,500}", url):
            raise CourseError(f"OCS 配置第 {idx} 项的 url 必须以 http:// 或 https:// 开头")
        method = str(item.get("method") or "get").strip().lower()
        if method not in {"get", "post"}:
            raise CourseError(f"OCS 配置第 {idx} 项不支持的请求方法：{method}")
        content_type = str(item.get("contentType") or ("json" if method == "post" else "form")).strip().lower()
        headers = item.get("headers") or {}
        if not isinstance(headers, dict):
            raise CourseError(f"OCS 配置第 {idx} 项的 headers 必须为对象")
        payload_data = item.get("data") or {}
        if not isinstance(payload_data, dict):
            raise CourseError(f"OCS 配置第 {idx} 项的 data 必须为对象")
        cleaned.append({
            "name": str(item.get("name") or f"OCS题库 #{idx}").strip(),
            "url": url,
            "method": method,
            "contentType": content_type,
            "headers": {str(k): str(v) for k, v in headers.items()},
            "data": payload_data,
            "handler": str(item.get("handler") or "").strip(),
            "enabled": bool(item.get("enabled", True)),
        })
    return cleaned


def _subst_ocs_value(value: Any, variables: dict[str, str]) -> Any:
    if isinstance(value, str):
        out = value
        for k, v in variables.items():
            out = out.replace(f"${{{k}}}", v)
        return out
    if isinstance(value, dict):
        return {k: _subst_ocs_value(v, variables) for k, v in value.items()}
    if isinstance(value, list):
        return [_subst_ocs_value(v, variables) for v in value]
    return value


def _lookup_dotted_path(obj: Any, dotted: str) -> Any:
    cur = obj
    for part in dotted.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
            cur = cur[int(part)]
        else:
            return None
    return cur


def extract_ocs_answer(response_data: Any, handler_hint: str = "") -> list[str]:
    """Safely extract answer(s) from an OCS HTTP JSON response without JS eval."""
    if response_data is None:
        return []
    if isinstance(response_data, str):
        val = response_data.strip()
        return [val] if val else []
    if not isinstance(response_data, dict):
        return []

    # Check common explicit failure indicators in OCS backends
    if response_data.get("success") is False:
        return []
    code = response_data.get("code")
    if isinstance(code, int) and code in {0, -1, 400, 401, 403, 404, 429, 500}:
        # Some OCS APIs use code==0 as success (only if data/answer is non-empty); check carefully
        if code != 0:
            return []

    # 1) Inspect safe dotted paths mentioned in `handler` (e.g. `[res.data.question, res.data.answer]` or `res.ans`)
    if handler_hint:
        prioritized: list[str] = []
        # OCS convention: handler returns `[question, answer]` -> prioritize paths from the 2nd tuple element!
        for _first, second in re.findall(r"\[\s*([^,\]]+?)\s*,\s*([^,\]]+?)\s*\]", handler_hint):
            prioritized.extend(re.findall(r"\bres\.([A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*)", second))
        all_paths = re.findall(r"\bres\.([A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)*)", handler_hint)
        _ans_leaves = {"answer", "answers", "ans", "da", "result", "value"}
        _skip_leaves = {"question", "title", "q", "code", "msg", "message", "status", "success"}
        ans_paths = [p for p in all_paths if p.split(".")[-1].casefold() in _ans_leaves]
        other_paths = [p for p in all_paths if p.split(".")[-1].casefold() not in _skip_leaves]
        seen_p: set[str] = set()
        for dotted in (*prioritized, *ans_paths, *other_paths):
            if dotted in seen_p:
                continue
            seen_p.add(dotted)
            val = _lookup_dotted_path(response_data, dotted)
            if isinstance(val, (str, list, bool)) and val not in ("", []):
                return [val] if isinstance(val, (str, bool)) else [str(x) for x in val if str(x).strip()]

    # 2) Standard OCS / Chaoxing answer API response fields
    for dotted in (
        "data.answer",
        "data.answers",
        "data.ans",
        "data.da",
        "data.data",
        "answer",
        "answers",
        "ans",
        "da",
        "result.answer",
        "result",
        "data",
    ):
        val = _lookup_dotted_path(response_data, dotted)
        if isinstance(val, bool):
            return ["对" if val else "错"]
        if isinstance(val, str) and val.strip():
            # Skip generic status messages like "success" / "未找到"
            low = val.strip().casefold()
            if low in {"ok", "success", "error", "fail", "none", "null", "未找到", "暂无答案", "无答案"}:
                continue
            return [val.strip()]
        if isinstance(val, list) and val:
            if all(isinstance(x, str) for x in val):
                cleaned = [x.strip() for x in val if x.strip()]
                if cleaned:
                    return cleaned
            elif isinstance(val[0], dict):
                nested = extract_ocs_answer(val[0], handler_hint)
                if nested:
                    return nested
    return []


def query_ocs_wrapper(
    wrapper: dict,
    *,
    title: str,
    kind: str,
    options: Sequence[str] = (),
    timeout: float = 8.0,
) -> tuple[list[str], str]:
    """Query a single OCS answererWrapper endpoint and return `(raw_answers, error)`."""
    variables = {
        "title": str(title or "").strip(),
        "question": str(title or "").strip(),
        "type": OCS_TYPE_MAP.get(normalize_kind(kind) or kind, "single"),
        "options": "\n".join(str(o).strip() for o in (options or ()) if str(o).strip()),
    }
    url = _subst_ocs_value(wrapper["url"], variables)
    headers = {"User-Agent": "MaaCourse-OCS/1.0", **_subst_ocs_value(wrapper.get("headers") or {}, variables)}
    data = _subst_ocs_value(wrapper.get("data") or {}, variables)
    method = str(wrapper.get("method") or "get").lower()
    content_type = str(wrapper.get("contentType") or ("json" if method == "post" else "form")).lower()

    body = None
    if method == "get":
        if data:
            sep = "&" if "?" in url else "?"
            url = f"{url}{sep}{urlencode({k: str(v) for k, v in data.items()})}"
    else:
        if content_type == "form":
            headers.setdefault("Content-Type", "application/x-www-form-urlencoded; charset=utf-8")
            body = urlencode({k: str(v) for k, v in data.items()}).encode("utf-8")
        else:
            headers.setdefault("Content-Type", "application/json; charset=utf-8")
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")

    request = Request(url, data=body, headers=headers, method=method.upper())
    try:
        with urlopen(request, timeout=timeout) as resp:
            raw = resp.read(256 * 1024).decode("utf-8", errors="replace").strip()
    except (HTTPError, URLError, TimeoutError, OSError) as err:
        return [], f"OCS 接口请求失败：{err}"

    if not raw:
        return [], "OCS 接口返回空白"
    try:
        parsed = json.loads(raw)
    except ValueError:
        parsed = raw
    answers = extract_ocs_answer(parsed, wrapper.get("handler", ""))
    return answers, ""


class OCSConfigStore:
    """Persists OCS `answererWrappers` settings under `<runtime>/ocs_wrappers.json`."""

    def __init__(self, runtime: Path | str = RUNTIME):
        self.path = Path(runtime) / "ocs_wrappers.json"

    def load(self) -> dict:
        default = {"enabled": False, "auto_cache": True, "wrappers": []}
        if not self.path.is_file():
            return default
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return default
            wrappers = validate_ocs_wrappers(data.get("wrappers") or [])
            return {
                "enabled": bool(data.get("enabled", False)),
                "auto_cache": bool(data.get("auto_cache", True)),
                "wrappers": wrappers,
            }
        except (OSError, ValueError, CourseError):
            return default

    def save(self, *, enabled: bool, auto_cache: bool, wrappers: Any) -> dict:
        validated = validate_ocs_wrappers(wrappers)
        payload = {
            "enabled": bool(enabled),
            "auto_cache": bool(auto_cache),
            "wrappers": validated,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)
        return payload


class QuestionBankResolver:
    """Unified quiz-time resolver: Local Question Bank -> OCS Wrappers -> AI fallback."""

    def __init__(
        self,
        runtime: Path | str = RUNTIME,
        *,
        use_local: bool = True,
        use_ocs: bool = True,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        auto_accept_fuzzy: bool = False,
        ocs_query_fn=None,
    ):
        self.runtime = Path(runtime)
        self.store = QuestionBankStore(self.runtime / "question_bank.sqlite3")
        self.ocs_store = OCSConfigStore(self.runtime)
        self.use_local = bool(use_local)
        self.use_ocs = bool(use_ocs)
        self.similarity_threshold = float(similarity_threshold)
        self.auto_accept_fuzzy = bool(auto_accept_fuzzy)
        self._ocs_query_fn = ocs_query_fn or query_ocs_wrapper

    def resolve(
        self,
        *,
        stem: str,
        kind: str,
        live_options: Sequence[str] = (),
        available_letters: Sequence[str] = (),
        expected_blanks: int = 0,
        course_key: str = "",
        task_id: str = "",
        course_name: str = "",
        chapter: str = "",
        question_number: int = 0,
    ) -> tuple[AnalysisResult | None, BankMatch]:
        norm_kind = normalize_kind(kind)
        kind_label = KIND_LABELS.get(norm_kind or "", str(kind))
        if norm_kind not in KINDS or not normalize_stem(stem):
            return None, BankMatch(False, "miss", "miss", detail="题干或题型无法匹配")

        # 1) Local SQLite Question Bank
        if self.use_local:
            match = self.store.match_local(
                stem=stem,
                kind=norm_kind,
                live_options=live_options,
                available_letters=available_letters,
                expected_blanks=expected_blanks,
                course_key=course_key,
                threshold=self.similarity_threshold,
            )
            if match.matched:
                needs_review = match.conflict or (match.level == "fuzzy" and not self.auto_accept_fuzzy)
                prefix = (
                    f"[本地题库·精确命中]"
                    if match.level == "exact"
                    else f"[本地题库·近似命中 {match.similarity:.0%}]"
                )
                if match.conflict:
                    prefix += "（存在多条冲突答案，请核对）"
                expl = f"{prefix} {match.explanation}".strip()
                result = AnalysisResult(kind_label, stem, match.answer, expl, needs_review)
                self.store.record_event(
                    task_id=task_id,
                    course_name=course_name,
                    chapter=chapter,
                    question_number=question_number,
                    kind=norm_kind,
                    stem=stem,
                    options=live_options,
                    match_level=match.level,
                    source="local_bank",
                    similarity=match.similarity,
                    bank_question_id=match.question_id,
                    bank_answer=match.answer,
                    conflict=match.conflict,
                    adopted_source="local_bank" if not needs_review else "review",
                )
                return result, match

        # 2) OCS HTTP answererWrappers fallback
        if self.use_ocs:
            ocs_cfg = self.ocs_store.load()
            if ocs_cfg.get("enabled") and ocs_cfg.get("wrappers"):
                for wrapper in ocs_cfg["wrappers"]:
                    if not wrapper.get("enabled", True):
                        continue
                    raw_answers, err = self._ocs_query_fn(
                        wrapper, title=stem, kind=norm_kind, options=live_options
                    )
                    if not raw_answers:
                        continue
                    parsed_ans = parse_answer_field(raw_answers, norm_kind)
                    resolved, map_err = resolve_answer_for_live_options(
                        norm_kind,
                        parsed_ans,
                        (),
                        live_options,
                        available_letters=available_letters,
                        expected_blanks=expected_blanks,
                    )
                    if resolved is None:
                        continue
                    cached_id = None
                    if ocs_cfg.get("auto_cache", True):
                        try:
                            dups = self.store.find_duplicates(stem, norm_kind, threshold=0.98)
                            if not dups:
                                saved = self.store.add(
                                    stem=stem,
                                    kind=norm_kind,
                                    answer=parsed_ans,
                                    options=live_options,
                                    explanation=f"来自 OCS 题库（{wrapper.get('name', 'OCS')}）",
                                    source="ocs",
                                    status="pending",
                                    course_key=course_key,
                                )
                                cached_id = saved["id"]
                        except ValueError:
                            pass
                    match = BankMatch(
                        matched=True,
                        level="ocs",
                        source="ocs",
                        similarity=1.0,
                        answer=resolved,
                        raw_answer=tuple(parsed_ans),
                        explanation=f"[OCS题库·{wrapper.get('name', 'OCS')}]",
                        question_id=cached_id,
                    )
                    result = AnalysisResult(kind_label, stem, resolved, match.explanation, False)
                    self.store.record_event(
                        task_id=task_id,
                        course_name=course_name,
                        chapter=chapter,
                        question_number=question_number,
                        kind=norm_kind,
                        stem=stem,
                        options=live_options,
                        match_level="ocs",
                        source="ocs",
                        similarity=1.0,
                        bank_question_id=cached_id,
                        bank_answer=resolved,
                        adopted_source="ocs",
                    )
                    return result, match

        # 3) Miss — caller falls back to AI or manual review
        miss = BankMatch(False, "miss", "miss", detail="题库未命中")
        self.store.record_event(
            task_id=task_id,
            course_name=course_name,
            chapter=chapter,
            question_number=question_number,
            kind=norm_kind,
            stem=stem,
            options=live_options,
            match_level="miss",
            source="miss",
            adopted_source="ai",
        )
        return None, miss
