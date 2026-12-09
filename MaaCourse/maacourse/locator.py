"""OCR-first course and chapter locator with sticky template fallback."""

from enum import StrEnum
import json
import re
from sqlite3 import Error as DatabaseError
from time import time
import unicodedata

import numpy as np

from .device import CourseError, Match, RecognitionError, pixel_roi
from .progress import ReviewRequired


ENTRY_AREA = (0.035, 0.12, 0.90, 0.86)
TITLE_AREA = (0.08, 0.035, 0.80, 0.105)
TITLE_MISS_DEGRADE_THRESHOLD = 3
CHAPTER_MISMATCH_DEGRADE_THRESHOLD = 2
ENTRY_LINE_GAP_RATIO = 0.028
ELLIPSIS_SUFFIX = re.compile(r"(?:\.{2,}|…+|⋯+)\s*$")
TRAILING_BRACKET_SUFFIX = re.compile(r"(?:\s*[(\[（【][^)\]）】]{1,24}[)\]）】])+\s*$")
UNCLOSED_TRAILING_BRACKET = re.compile(r"\s*[(\[（【][^)\]）】]{0,24}$")


def course_key(text: str) -> tuple[str, str]:
    """Return (full_key, stripped_key) normalized for course title matching.

    - Converts full-width to half-width (NFKC), removes whitespace and middle-dots ('·').
    - stripped_key removes trailing bracketed semester/class suffixes like '（2026秋）', '(上)', '【1班】'.
    """
    from .page_preview import normalize

    nfkc = unicodedata.normalize("NFKC", str(text or "")).replace("·", "").replace("•", "").strip()
    full_key = normalize(nfkc)
    stripped_raw = TRAILING_BRACKET_SUFFIX.sub("", nfkc).strip()
    stripped_key = normalize(stripped_raw) or full_key
    return full_key, stripped_key


class Strategy(StrEnum):
    OCR = "ocr"
    TEMPLATE = "template"


def _combined_box(boxes):
    left = min(box[0] for box in boxes)
    top = min(box[1] for box in boxes)
    right = max(box[0] + box[2] for box in boxes)
    bottom = max(box[1] + box[3] for box in boxes)
    return (int(left), int(top), int(right - left), int(bottom - top))


def _boxes_overlap_x(first, second, tolerance):
    left = max(first[0], second[0])
    right = min(first[0] + first[2], second[0] + second[2])
    return right >= left or abs(first[0] - second[0]) <= tolerance


class CourseLocator:
    """Locate course entry, verify course title, and read chapter rows (OCR first, template fallback)."""

    def __init__(self, nav, course):
        self.nav = nav
        self.course = course
        self.strategy = {
            "entry": Strategy.OCR,
            "title": Strategy.OCR,
            "chapter": Strategy.OCR,
        }
        self.fallback_log: list[tuple[str, str, float]] = []
        self._title_cache_frame = None
        self._title_cache_result: bool | None = None
        self._title_miss_streak = 0
        self._chapter_mismatch_streak = 0
        self._chapter_rows_frame = None
        self._chapter_rows_cache = None

    def expected_title_keys(self) -> tuple[set[str], set[str]]:
        names = [self.course.get("name", ""), *(self.course.get("title_aliases") or ())]
        full_keys: set[str] = set()
        stripped_keys: set[str] = set()
        for raw in names:
            if not isinstance(raw, str) or not raw.strip():
                continue
            fk, sk = course_key(raw)
            if fk:
                full_keys.add(fk)
            if sk:
                stripped_keys.add(sk)
        return full_keys, stripped_keys

    def expected_titles(self) -> set[str]:
        full_keys, stripped_keys = self.expected_title_keys()
        return full_keys | stripped_keys

    def has_template(self, stage: str, *, chapter_id: str | None = None) -> bool:
        if stage in {"entry", "title"}:
            spec = self.course.get(stage)
            return isinstance(spec, dict) and bool(spec.get("template"))
        if stage == "chapter":
            chapters = self.course.get("chapters") or ()
            if chapter_id is not None:
                return any(ch.get("id") == chapter_id and bool(ch.get("template")) for ch in chapters)
            return any(bool(ch.get("template")) for ch in chapters)
        return False

    def degrade(self, stage: str, reason: str, *, chapter_id: str | None = None):
        if stage not in self.strategy:
            raise ValueError(f"未知的定位阶段：{stage}")
        if not self.has_template(stage, chapter_id=chapter_id):
            course_name = self.course.get("name", "")
            if stage == "entry":
                raise CourseError(f"OCR 无法定位课程入口（{reason}），且「{course_name}」未配置课程入口样本")
            if stage == "title":
                raise CourseError(f"OCR 无法核对课程标题（{reason}），且「{course_name}」未配置课程标题样本")
            if chapter_id is not None:
                raise ReviewRequired(f"OCR 无法定位章节 {chapter_id}（{reason}），且该章没有样本")
            raise ReviewRequired(f"OCR 无法定位章节（{reason}），且该课程没有章节样本")

        if self.strategy[stage] == Strategy.TEMPLATE:
            return
        self.strategy[stage] = Strategy.TEMPLATE
        now = time()
        self.fallback_log.append((stage, reason, now))
        if stage == "title":
            self._title_cache_frame = None
            self._title_cache_result = None
            self._title_miss_streak = 0
        elif stage == "chapter":
            self._chapter_mismatch_streak = 0
        payload = {
            "event": "locator_fallback",
            "stage": stage,
            "reason": reason,
            "course": self.course.get("name"),
        }
        try:
            self.nav.diagnostics(json.dumps(payload, ensure_ascii=False))
        except (AttributeError, DatabaseError, OSError):
            pass

    def _ocr(self, frame, area):
        from .page_preview import PageRecognizer

        if not isinstance(frame, np.ndarray) or not frame.size:
            return []
        try:
            hits = PageRecognizer(self.nav.device).ocr(frame, roi=pixel_roi(frame, area))
        except RecognitionError:
            return []
        if not isinstance(hits, (list, tuple)):
            return []
        return sorted(hits, key=lambda hit: (hit.box[1], hit.box[0]))

    @staticmethod
    def _match_tier(raw_text: str, full_targets: set[str], stripped_targets: set[str]) -> int | None:
        """Return match tier: 1=full exact, 2=stripped exact, 3=ellipsis prefix, 4=60% fragment, or None."""
        from .page_preview import normalize

        cleaned = unicodedata.normalize("NFKC", str(raw_text or "")).replace("·", "").replace("•", "").strip()
        if not cleaned:
            return None
        cand_full, cand_stripped = course_key(cleaned)
        if cand_full and cand_full in full_targets:
            return 1
        if cand_stripped and cand_stripped in stripped_targets:
            return 2

        if ELLIPSIS_SUFFIX.search(cleaned):
            prefix_raw = ELLIPSIS_SUFFIX.sub("", cleaned).strip()
            prefix_full = normalize(prefix_raw)
            prefix_no_bracket = normalize(UNCLOSED_TRAILING_BRACKET.sub("", prefix_raw).strip())
            for prefix in (prefix_full, prefix_no_bracket):
                if len(prefix) < 4:
                    continue
                if any(
                    target.startswith(prefix) and len(prefix) >= len(target) * 0.40
                    for target in (full_targets | stripped_targets)
                ):
                    return 3

        if len(cand_stripped) >= 6:
            if any(
                len(cand_stripped) >= round(len(target) * 0.60) and cand_stripped in target
                for target in stripped_targets
            ):
                return 4
        return None

    def find_entry(self, frame) -> Match | None:
        self.nav.check_cancelled()
        if self.strategy["entry"] == Strategy.TEMPLATE:
            return self.nav.course_match(frame, "entry")

        full_targets, stripped_targets = self.expected_title_keys()
        if not full_targets or not isinstance(frame, np.ndarray) or not frame.size:
            return None
        lines = self._ocr(frame, ENTRY_AREA)
        if not lines:
            return None

        height, width = frame.shape[:2]
        max_gap = ENTRY_LINE_GAP_RATIO * height
        x_tolerance = 0.18 * width

        # Build single-line and vertically-wrapped multi-line candidate entries with their best tier.
        candidates: list[tuple[int, Match, frozenset[int]]] = []

        for idx, line in enumerate(lines):
            tier = self._match_tier(line.text, full_targets, stripped_targets)
            if tier is not None:
                candidates.append((tier, Match(tuple(line.box), float(line.score)), frozenset({idx})))

        for idx, first in enumerate(lines):
            group = [idx]
            text_parts = [first.text]
            prev = first
            for nxt in range(idx + 1, len(lines)):
                if len(group) >= 3:
                    break
                cand = lines[nxt]
                gap = cand.box[1] - (prev.box[1] + prev.box[3])
                if gap < -0.008 * height:
                    continue
                if gap >= max_gap:
                    break
                if not _boxes_overlap_x(prev.box, cand.box, x_tolerance):
                    continue
                group.append(nxt)
                text_parts.append(cand.text)
                prev = cand
                tier = self._match_tier("".join(text_parts), full_targets, stripped_targets)
                if tier is not None:
                    boxes = [tuple(lines[i].box) for i in group]
                    score = min(float(lines[i].score) for i in group)
                    candidates.append((tier, Match(_combined_box(boxes), score), frozenset(group)))

        if not candidates:
            return None

        # Deduplicate overlapping line groups belonging to the same card, keeping best tier.
        candidates.sort(key=lambda item: (item[0], -item[1].score))
        chosen: list[tuple[int, Match, frozenset[int]]] = []
        for tier, match, idxs in candidates:
            if any(
                (idxs & other_idxs)
                or abs(match.box[1] - other_match.box[1]) < max(match.box[3], other_match.box[3])
                for _, other_match, other_idxs in chosen
            ):
                continue
            chosen.append((tier, match, idxs))

        best_tier = min(tier for tier, _, _ in chosen)
        top_matches = [match for tier, match, _ in chosen if tier == best_tier]

        if len(top_matches) > 1:
            self.degrade("entry", f"同屏匹配到 {len(top_matches)} 个同名课程入口")
            return self.nav.course_match(frame, "entry")
        return top_matches[0]

    def title_matches(self, frame) -> bool:
        self.nav.check_cancelled()
        if self.strategy["title"] == Strategy.TEMPLATE:
            return bool(self.nav.course_match(frame, "title"))

        if frame is self._title_cache_frame and self._title_cache_result is not None:
            return self._title_cache_result

        full_targets, stripped_targets = self.expected_title_keys()
        lines = self._ocr(frame, TITLE_AREA)
        joined_text = "".join(line.text for line in lines) if lines else ""
        matched = bool(
            full_targets
            and (
                (joined_text and self._match_tier(joined_text, full_targets, stripped_targets) in {1, 2, 3})
                or any(self._match_tier(line.text, full_targets, stripped_targets) in {1, 2, 3} for line in lines)
            )
        )
        if matched:
            self._title_miss_streak = 0
        else:
            self._title_miss_streak += 1
            miss_threshold = 1 if self.strategy["entry"] == Strategy.TEMPLATE else TITLE_MISS_DEGRADE_THRESHOLD
            if self._title_miss_streak >= miss_threshold and self.has_template("title"):
                self.degrade("title", f"页头标题 OCR 连续 {self._title_miss_streak} 帧未匹配")
                matched = bool(self.nav.course_match(frame, "title"))

        self._title_cache_frame = frame
        self._title_cache_result = matched
        return matched

    def record_chapter_mismatch(self, expected_id: str, observed_id: str):
        if self.strategy["chapter"] != Strategy.OCR:
            return
        self._chapter_mismatch_streak += 1
        if self._chapter_mismatch_streak >= CHAPTER_MISMATCH_DEGRADE_THRESHOLD:
            self.degrade(
                "chapter",
                f"点击进入章节 {expected_id} 后连续 {self._chapter_mismatch_streak} 次识别为章节 {observed_id}",
                chapter_id=expected_id,
            )

    def reset_chapter_mismatch(self):
        self._chapter_mismatch_streak = 0

    def chapter_entries(self, frame, chapter_id=None, skip_chapters=(), *, pending_only=True):
        self.nav.check_cancelled()
        if self.strategy["chapter"] == Strategy.TEMPLATE:
            return self.nav.template_chapter_entries(
                frame, chapter_id=chapter_id, skip_chapters=skip_chapters, pending_only=pending_only
            )

        from .navigation import ChapterMatch
        from .page_preview import PageRecognizer

        rows = self.nav.chapter_number_rows(frame)
        matches = []
        for row, badge in rows:
            cid = row.chapter
            if cid in skip_chapters or (chapter_id and chapter_id != cid):
                continue
            if badge is not None:
                pending = badge.label != "绿色徽标"
                no_task = False
            else:
                pending = None
                no_task = bool(isinstance(frame, np.ndarray) and PageRecognizer.blank_chapter_badge(frame, row))
            if pending_only and pending is not True:
                continue
            matches.append(ChapterMatch(cid, Match(tuple(row.box), float(row.score or 0.0)), pending, no_task))
        return sorted(matches, key=lambda entry: (entry.match.box[1], -entry.match.score))
