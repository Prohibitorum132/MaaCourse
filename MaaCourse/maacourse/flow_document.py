"""Open and verify a single visible attachment in a built-in content-flow chapter."""

from difflib import SequenceMatcher
from pathlib import PurePosixPath
import re
from unicodedata import normalize as unicode_normalize

import numpy as np
from PIL import Image

from .device import pixel_roi
from .layouts import FLOW, builtin_layout
from .navigation import PageTimeout
from .page_preview import CHAPTER_NUMBER, PageRecognizer, inside, normalize, parse_chapter_number, recognize_page
from .progress import ReviewRequired


CHAPTER_ACTIVITY = ".ChapterDetailActivity"
CHAPTER_TITLE_REGION = (.02, .12, .88, .080)
SUPPORTED_SUFFIXES = {".pdf", ".ppt", ".pptx", ".doc", ".docx", ".xls", ".xlsx"}
VIEWER_WAIT = 25


def supported_attachment(label):
    return PurePosixPath(label).suffix.casefold() in SUPPORTED_SUFFIXES


def flow_chapter(device, frame):
    recognizer = PageRecognizer(device)
    lines = recognizer.ocr(frame, roi=pixel_roi(frame, (0, .04, 1, .21)))
    title_region = pixel_roi(frame, CHAPTER_TITLE_REGION)
    heading_region = pixel_roi(frame, (.35, .044, .30, .071))
    discussion_region = pixel_roi(frame, (.82, .04, .18, .089))
    if not any(normalize(line.text) == "章节" and inside(line.box, heading_region) for line in lines):
        return None
    if not any(normalize(line.text) == "讨论" and inside(line.box, discussion_region) for line in lines):
        return None
    for line in lines:
        if inside(line.box, title_region) and (parsed := parse_chapter_number(line.text)):
            return parsed[0]
    return None


def attachment_in_preview(preview, chapter):
    titles = {e.chapter for e in preview.elements if e.kind == "chapter_title"}
    if preview.page != FLOW or titles != {chapter}:
        raise ReviewRequired("未可靠核对无标签正文的章节编号，已保留页面供人工核对。")
    if any(e.kind in {"video", "quiz", "embedded"} for e in preview.elements):
        raise ReviewRequired("本章含视频、测验或内嵌课件，当前支持单附件章节，请核对该页面。")
    documents = [e for e in preview.elements if e.kind == "attachment"]
    if len(documents) != 1 or not documents[0].confirmed:
        raise ReviewRequired("当前画面未确认唯一附件，请核对附件卡片或调整到正文顶部。")
    document = documents[0]
    if not supported_attachment(document.label):
        raise ReviewRequired("当前附件格式需要人工处理。")
    return document


def attachment_viewer_kind(nav, activity, filename, *, for_exit=False):
    from .document import is_document_viewer

    if is_document_viewer(nav, activity):
        return "native"
    package, _, component = (activity or "").partition("/")
    suffix = PurePosixPath(filename).suffix.casefold()
    if package not in WPS_PACKAGES or suffix not in {".doc", ".docx"}:
        return None
    if for_exit:
        return "wps"
    if "edit" not in component.casefold() and re.search(r"writer|word|docx|reader|readmode|preview", component, re.I):
        return "wps"
    return None


def same_attachment_title(visible, expected, *, allow_extensionless=False):
    visible = unicode_normalize("NFKC", visible).strip()
    expected = unicode_normalize("NFKC", expected).strip()
    if normalize(visible) == normalize(expected):
        return True
    expected_file = PurePosixPath(expected)
    visible_file = PurePosixPath(visible)
    if allow_extensionless and not visible_file.suffix:
        return normalize(visible) == normalize(expected_file.stem)
    if visible_file.suffix.casefold() != expected_file.suffix.casefold():
        return False
    actual, reference = normalize(visible_file.stem), normalize(expected_file.stem)
    if len(reference) < 7 or re.findall(r"[0-9]+", actual) != re.findall(r"[0-9]+", reference):
        return False
    return (actual[:2] == reference[:2] and actual[-2:] == reference[-2:]
            and SequenceMatcher(None, actual, reference, autojunk=False).ratio() >= .875)


_VIEWER_BUSY_WORDS = ("加载中", "正在加载", "下载中", "正在打开", "打开失败", "加载失败", "网络异常", "网络连接失败")


def _viewer_confirmed_by_tree(nav, expected_name: str, viewer: str) -> bool | None:
    """Confirm attachment viewer via UIAutomator tree when available (faster and immune to faint covers)."""
    from .ui_tree import UITreeProvider

    provider = getattr(nav, "ui_tree", None)
    if not isinstance(provider, UITreeProvider):
        return None
    snap = provider.snapshot("attachment_viewer", force=True)
    if snap is None or snap.status == "wrong_package":
        return None
    visible_labels = [n.label for n in snap.nodes if n.visible and n.label]
    if any(any(word in lbl for word in _VIEWER_BUSY_WORDS) for lbl in visible_labels):
        return False
    title_ok = any(
        same_attachment_title(lbl, expected_name, allow_extensionless=(viewer == "wps"))
        for lbl in visible_labels
    )
    if not title_ok:
        return None
    # Verify a non-trivial content view / WebView / PDF canvas exists below the top bar.
    w, h = snap.size or (720, 1280)
    has_body = any(
        n.visible
        and (n.bounds[3] - n.bounds[1]) >= h * 0.25
        and (n.bounds[2] - n.bounds[0]) >= w * 0.50
        and n.bounds[1] >= h * 0.08
        for n in snap.nodes
    )
    return True if has_body else None


def viewer_content(nav, frame, expected_name):
    activity = nav.foreground_activity()
    viewer = attachment_viewer_kind(nav, activity, expected_name)
    if not viewer:
        if not activity or not activity.startswith(f"{nav.app_package}/"):
            raise ReviewRequired("附件已离开学习通，请在模拟器中核对打开方式。")
        return False
    tree_verdict = _viewer_confirmed_by_tree(nav, expected_name, viewer)
    if tree_verdict is not None:
        return tree_verdict
    recognizer = PageRecognizer(nav.device)
    # The first slide can start immediately below the title and add its own
    # text to the OCR result if the region extends into the document.
    title_area = pixel_roi(frame, (.10, .036, .84, .075))
    lines = sorted(recognizer.ocr(frame, roi=title_area), key=lambda hit: hit.box[1])
    titles = [line.text for line in lines]
    titles.append("".join(titles))
    if not any(same_attachment_title(title, expected_name, allow_extensionless=viewer == "wps") for title in titles):
        return False
    x, y, w, h = pixel_roi(frame, (.07, .20, .86, .64))
    body = frame[y:y + h, x:x + w]
    # The viewer renders review text in color or faint gray scans. Measure contrast against page background.
    luma = body @ (0.114, 0.587, 0.299)
    bg_luma = float(np.percentile(luma, 90))
    ink = (luma < 185) | ((bg_luma >= 210) & (bg_luma - luma >= 22))
    rows = ink.mean(axis=1) >= .04
    # Require visible content across the viewport rather than a filename or centered spinner.
    return bool(rows.sum() >= h * .08 and rows[:h // 3].any() and rows[h // 3:].any())


def open_flow_attachment(nav, frame, document):
    if getattr(nav, "read_only", False):
        nav.require_writable("打开附件")
    if not document.confirmed or not supported_attachment(document.label):
        raise ReviewRequired("未能核实原附件卡片及其文件格式")
    click_attachment(nav, frame, document)
    nav.report(f"已打开附件「{document.label}」，正在确认正文")


def verify_flow_attachment(nav, name, *, seconds=VIEWER_WAIT):
    consecutive = 0

    def loaded(image):
        nonlocal consecutive
        consecutive = consecutive + 1 if viewer_content(nav, image, name) else 0
        return consecutive >= 2

    return nav.wait_for(loaded, "未确认附件阅读器已显示正文", seconds)


def view_flow_attachment(nav, chapter, frame, *, document=None, recover=False):
    if getattr(nav, "read_only", False):
        nav.require_writable("打开附件")
    if document is None:
        image = Image.fromarray(np.ascontiguousarray(frame[:, :, ::-1]))
        preview = recognize_page(image, [builtin_layout(FLOW)], cancel=getattr(nav, "cancel", None))
        nav.check_cancelled()
        document = attachment_in_preview(preview, chapter)
    if not document.confirmed or not supported_attachment(document.label):
        raise ReviewRequired("未能核实原附件卡片及其文件格式")

    def wait_viewer(seconds):
        return verify_flow_attachment(nav, document.label, seconds=seconds)

    def open_card(source, card):
        open_flow_attachment(nav, source, card)
        return wait_viewer(VIEWER_WAIT)

    if recover:
        from .flow_media import chapter_viewports, flow_elements

        def open_original(directory):
            locate = getattr(nav, "reopen_content_attachment", None)
            if locate is not None:
                image, card = locate(directory)
                return open_card(image, card)
            selected = nav.find_chapter(directory, chapter, pending_only=False)
            details = nav.load_chapter(selected, retry=False)
            positions = []

            def cards(image):
                return (candidate for candidate in flow_elements(nav, image) if candidate.kind == "attachment"
                        and candidate.confirmed and candidate.label == document.label
                        and not candidate.evidence.startswith("自定义"))

            last = details
            for last, offset in chapter_viewports(nav, details):
                for candidate in cards(last):
                    position = candidate.box[1] + offset
                    if all(abs(position - prior) > 14 for prior in positions):
                        positions.append(position)
            if len(positions) > 1:
                raise ReviewRequired("附件同名，无法核实原附件身份")
            if positions:
                for image, offset in chapter_viewports(nav, last):
                    found = [item for item in cards(image) if abs(item.box[1] + offset - positions[0]) <= 14]
                    if len(found) == 1:
                        return open_card(image, found[0])
            raise PageTimeout("未重新找到原附件")

        nav.recover_page(lambda: open_card(frame, document), lambda: wait_viewer(4),
                         lambda: open_original(nav.return_to_chapters()),
                         lambda: open_original(nav.load_course_chapters(*nav.recover_app(), retry=False)),
                         target=f"attachment:{document.label}")
    else:
        try:
            open_card(frame, document)
        except PageTimeout as error:
            raise ReviewRequired(f"{error}，请核对下载、预览或打开提示。") from error
    nav.report(f"已确认附件「{document.label}」的正文画面")
    return document.label


WPS_PACKAGES = frozenset({"cn.wps.moffice", "cn.wps.moffice_eng"})
SLIDE_PAGES = re.compile(r"^(?:第)?\s*(\d{1,4})\s*(?:[/／]|共)\s*(\d{1,4})\s*(?:页)?$")


def is_slide_viewer(nav, activity):
    from .document import is_document_viewer

    package, _, component = (activity or "").partition("/")
    return is_document_viewer(nav, activity) or (
        package in WPS_PACKAGES and re.search(r"ppt|presentation", component, re.IGNORECASE) is not None
        and "edit" not in component.casefold()
    )


def slide_viewer_state(nav, frame, title):
    from .container_coverage import NumberedPage
    from .device import Match

    if not is_slide_viewer(nav, nav.foreground_activity()):
        return None
    recognizer = PageRecognizer(nav.device)
    header = recognizer.ocr(frame, roi=pixel_roi(frame, (.08, .025, .88, .14)))
    if not any(normalize(line.text) == normalize(title) for line in header):
        return None
    controls = recognizer.ocr(frame, roi=pixel_roi(frame, (.04, .70, .92, .29)))
    pages = {}
    buttons = {"previous": [], "following": []}
    for line in controls:
        if line.score < .80:
            continue
        if page := SLIDE_PAGES.fullmatch(line.text.strip()):
            number, total = map(int, page.groups())
            if 1 <= number <= total:
                pages[number, total] = line.box
        if line.score >= .88:
            label = normalize(line.text)
            if label in {"上一页", "上一张"}:
                buttons["previous"].append(Match(tuple(line.box), line.score))
            elif label in {"下一页", "下一张"}:
                buttons["following"].append(Match(tuple(line.box), line.score))
    if len(pages) != 1:
        return None
    number, total = next(iter(pages))
    previous, following = (hits[0] if len(hits) == 1 else None for hits in buttons.values())
    return NumberedPage(number, total, previous, following)


def view_embedded_slides(nav, frame, entry):
    """Open a separately verifiable viewer. Advance using verified preview controls."""
    if getattr(nav, "read_only", False):
        nav.require_writable("打开内嵌课件")
    from .container_coverage import cover_numbered_pages

    click_attachment(nav, frame, entry)

    def state(image):
        return slide_viewer_state(nav, image, entry.label)

    _, progress = nav.wait_for(state, "未确认原课件预览的标题和页码", VIEWER_WAIT)
    coverage = cover_numbered_pages(nav, progress, state)
    nav.report(f"课件「{entry.label}」已核实第 1 至 {coverage['last']} 页")
    return f"预览标题已核实，连续覆盖第 1 至 {coverage['last']} 页"


def click_attachment(nav, frame, document):
    # Recheck the same screenshot region after recognition, before sending input.
    current = nav.capture()
    activity = nav.foreground_activity() or ""
    if (not activity.startswith(f"{nav.app_package}/") or not activity.endswith(CHAPTER_ACTIVITY)
            or current.shape != frame.shape or not nav.same_list(frame, current, (.03, .10, .94, .87))):
        raise ReviewRequired("识别附件期间画面发生变化，请核对当前页面。")
    x, y, width, height = document.box
    nav.click((x + width // 2, y + height // 2))
