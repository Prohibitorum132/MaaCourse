import numpy as np

from .device import CourseError, pixel_roi
from .layouts import FLOW
from .navigation import PageTimeout


DOCUMENT_LOAD_SECONDS = 15
DOCUMENT_VIEW_SECONDS = 4
DOCUMENT_TABS = {"handout": "讲义", "courseware": "课件"}
VIEWER_TITLE = (0.15, 0.046, 0.76, 0.060)
WRAPPED_TITLE_LINE = (0.15, 0.075, 0.76, 0.035)
PDF_VIEWER_ACTIVITY = ".webapp.ui.WebAppCommonViewer"
CHAPTER_TITLE = (0.025, 0.12, 0.93, 0.098)


def pdf_title(navigation, frame):
    # A long filename wraps. OCR of the full title and the second line cover
    # both layouts without depending on the Chinese part of the filename.
    for area in (VIEWER_TITLE, WRAPPED_TITLE_LINE):
        x, y, width, height = pixel_roi(frame, area)
        crop = frame[y:y + height, x:x + width]
        columns = np.flatnonzero((crop.max(axis=2) < 155).any(axis=0))
        if columns.size:
            crop = crop[:, max(0, columns[0] - 5):columns[-1] + 6]
        title = navigation.device.read_text(np.ascontiguousarray(crop), r".+")
        if title and title.strip().casefold().endswith(".pdf"):
            return True
    return False


def pdf_viewer(navigation, frame):
    activity = navigation.foreground_activity()
    if is_document_viewer(navigation, activity):
        # The preceding tap matched a PDF card. The native viewer can wrap
        # or elide the filename, so the visible title need not fit in one line.
        x, y, width, height = pixel_roi(frame, VIEWER_TITLE)
        title = frame[y:y + height, x:x + width]
        return np.count_nonzero(title.max(axis=2) < 155) >= 100
    return bool(activity and activity.startswith(f"{navigation.app_package}/") and pdf_title(navigation, frame))


def is_document_viewer(navigation, activity):
    return activity in {f"{navigation.app_package}/{PDF_VIEWER_ACTIVITY}",
                        f"{navigation.app_package}/{navigation.app_package}{PDF_VIEWER_ACTIVITY}"}


def document_ready(navigation, frame):
    if frame.shape[0] <= frame.shape[1]:
        return False

    # A PDF title can appear before the viewer paints its pages. Require
    # several separate lines of visible content inside the light page area.
    x, y, width, height = pixel_roi(frame, (0.13, 0.165, 0.74, 0.70))
    body = frame[y:y + height, x:x + width]
    lines = (body.max(axis=2) < 185).mean(axis=1) >= 0.025
    starts = np.flatnonzero(np.diff(np.r_[False, lines, False]))[::2]
    if len(starts) < 6 or np.mean(body.min(axis=2) > 220) < 0.80:
        return False

    return pdf_title(navigation, frame)


def verify_document(navigation):
    matches = 0

    def loaded(frame):
        nonlocal matches
        if not document_ready(navigation, frame):
            matches = 0
            return False
        activity = navigation.foreground_activity()
        matches = matches + 1 if activity and activity.startswith(f"{navigation.app_package}/") else 0
        return matches >= 2

    frame, _ = navigation.wait_for(loaded, "15 秒内未确认 PDF 阅读器已显示正文", DOCUMENT_LOAD_SECONDS)
    return frame


def view_chapter_documents(navigation, chapter_id, tabs=tuple(DOCUMENT_TABS)):
    if chapter_id not in {chapter["id"] for chapter in navigation.course["chapters"]}:
        raise CourseError(f"章节 {chapter_id} 没有配置识别样本")

    _, details = navigation.open_chapter(chapter_id)
    if getattr(navigation, "content_layout", None) == FLOW:
        from .flow_document import view_flow_attachment

        return view_flow_attachment(navigation, chapter_id, details)
    navigation.open_chapter_tab(details, chapter_id,
                                lambda frame: view_documents_from_details(navigation, frame, chapter_id, tabs))


def tab_button(navigation, frame, tab):
    if not (navigation.common_best(frame, "quiz_tab") or navigation.common_best(frame, "quiz_active")):
        return None
    return (navigation.common_best(frame, f"document_{tab}_active")
            or navigation.common_best(frame, f"document_{tab}_tab"))


def view_documents_from_details(navigation, details, chapter_id, tabs=tuple(DOCUMENT_TABS), *, allow_empty=False):
    history = navigation.progress_history
    if history is not None:
        key = navigation.device.address, navigation.course["name"], chapter_id
        viewed = history.viewed_documents(*key)
    else:
        viewed = set()

    for tab in tabs:
        label = DOCUMENT_TABS[tab]
        if tab in viewed:
            navigation.report(f"章节 {chapter_id} 的「{label}」已有查看记录")
            continue
        try:
            details = view_document_tab(navigation, details, chapter_id, tab, allow_empty=allow_empty)
        except PageTimeout as error:
            if history is not None and tab not in history.viewed_documents(*key):
                history.records.mark_needs_review(*key, tab, str(error), run_id=navigation.run_id)
            raise
    return details


def view_document_tab(navigation, details, chapter_id, tab, *, allow_empty):
    label = DOCUMENT_TABS[tab]
    if not navigation.common_best(details, f"document_{tab}_active"):
        button = tab_button(navigation, details, tab)
        if button is None:
            raise PageTimeout(f"未识别到「{label}」标签")
        navigation.tap(button)

    def first_pdf(frame):
        if not navigation.common_best(frame, f"document_{tab}_active"):
            return None
        return min(navigation.common_matches(frame, "document_pdf_icon"),
                   key=lambda hit: hit.center[1], default=None)

    history = navigation.progress_history
    key = navigation.device.address, navigation.course["name"], chapter_id
    try:
        details, card = navigation.wait_for(first_pdf, f"「{label}」未找到 PDF 文件", DOCUMENT_LOAD_SECONDS)
    except PageTimeout:
        if not allow_empty:
            raise
        visible = navigation.capture()
        active = navigation.common_best(visible, f"document_{tab}_active")
        if not active or not navigation.same_list(details, visible, CHAPTER_TITLE):
            raise
        top = sum(active.box[1::2])
        body = visible[top + 20:-16, 24:-24]
        if not body.size or float(np.mean(body.min(axis=2) < 225)) > 0.001:
            raise
        network = navigation.device_call(navigation.device.network_state)
        if network == "no_default_network":
            raise
        if history is not None and network == "validated_default_network":
            history.records.update_task(*key, tab, "not_applicable", source="empty_document_tab",
                                        run_id=navigation.run_id)
        navigation.report(f"章节 {chapter_id} 的「{label}」页面为空，继续检查其他内容")
        return visible

    navigation.tap(card)
    reader, _ = navigation.wait_for(lambda frame: pdf_viewer(navigation, frame),
                                     f"等待「{label}」PDF 阅读器打开超时", DOCUMENT_LOAD_SECONDS)
    navigation.report(f"已打开「{label}」PDF，停留 {DOCUMENT_VIEW_SECONDS} 秒")
    navigation.pause(DOCUMENT_VIEW_SECONDS)
    after = navigation.capture()
    if not navigation.same_list(reader, after, VIEWER_TITLE) or not pdf_viewer(navigation, after):
        raise PageTimeout(f"「{label}」PDF 在停留期间离开阅读器，请核对")
    if history is not None:
        history.mark_document_viewed(*key, tab)
    navigation.report(f"章节 {chapter_id} 的「{label}」PDF 已查看")
    return navigation.return_to_page(
        lambda frame: tab_button(navigation, frame, tab) and navigation.same_list(details, frame, CHAPTER_TITLE),
        f"查看「{label}」后未确认返回原章节详情",
    )
