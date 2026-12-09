"""Course-specific question headers; answer semantics remain in the quiz handler."""
import numpy as np

from .page_preview import PageRecognizer


def custom_question_headers(nav, sheet, footer_y):
    profile = getattr(nav, "content_profile", None)
    if not isinstance(profile, dict) or not any(
            rule["element"].startswith("question_") for rule in profile["rules"]):
        return []
    recognizer = PageRecognizer(nav.device)
    results = []
    end = min(footer_y, len(sheet))
    # Overlap preserves headers that straddle stitched viewport boundaries.
    for start in range(0, end, 1968):
        nav.check_cancelled()
        strip = np.ascontiguousarray(sheet[start:min(start + 2048, end)])
        if len(strip) < 40:
            continue
        lines = recognizer.ocr(strip) if any(r["method"] == "text" for r in profile["rules"]) else []
        for hit in recognizer.custom_elements(strip, lines, profile):
            if hit.confirmed and hit.kind.startswith("question_"):
                x, y, w, h = hit.box
                results.append(((x, y + start, w, h), hit.kind.removeprefix("question_")))
    return results
