"""In-group contrast tab selection and horizontal tab-strip overflow detection."""

from dataclasses import dataclass
from statistics import median

import numpy as np


PROMINENCE_THRESHOLD = 3.0
PEER_MAD_LIMITS = {
    "ink_dark": 18.0,
    "ink_ratio": 0.08,
    "fill_sat": 0.08,
    "fill_blue": 0.06,
    "underline": 0.10,
}
FEATURE_EPS = {
    "ink_dark": 5.0,
    "ink_ratio": 0.025,
    "fill_sat": 0.04,
    "fill_blue": 0.03,
    "underline": 0.06,
}


@dataclass(frozen=True)
class TabStyle:
    ink_dark: float      # Mean luminance of darkest 15% pixels inside text box (lower = darker)
    ink_ratio: float     # Ratio of ink pixels inside text box (higher = bolder)
    fill_sat: float      # Mean HSV saturation in 25%-expanded box (higher = solid colored pill)
    fill_blue: float     # Brand-blue pixel ratio in 25%-expanded box
    underline: float     # Longest thin saturated horizontal line in [bottom, bottom + 1.2h] / box width


def _longest_run(mask_1d: np.ndarray) -> int:
    if not mask_1d.size or not mask_1d.any():
        return 0
    edges = np.flatnonzero(np.diff(np.r_[False, mask_1d, False]))
    return int((edges[1::2] - edges[::2]).max(initial=0))


def _underline_score(frame: np.ndarray, box: tuple[int, int, int, int]) -> float:
    height, width = frame.shape[:2]
    x, y, w, h = map(int, box)
    if w <= 0 or h <= 0:
        return 0.0
    y0 = max(0, min(height, y + h))
    y1 = max(y0, min(height, y + h + max(8, round(h * 1.2))))
    pad_x = max(2, round(w * 0.15))
    x0 = max(0, x - pad_x)
    x1 = min(width, x + w + pad_x)
    if y1 <= y0 or x1 <= x0:
        return 0.0
    strip = frame[y0:y1, x0:x1].astype(np.int16)
    max_c = strip.max(axis=2)
    min_c = strip.min(axis=2)
    # Saturated colored indicator bar (brand blue, orange, green, etc.), excluding neutral dark text.
    sat_mask = ((max_c - min_c) >= 50) & (max_c >= 120)
    row_has = sat_mask.sum(axis=1) >= max(4, round(w * 0.18))
    if not row_has.any():
        return 0.0
    runs = np.flatnonzero(np.diff(np.r_[False, row_has, False]))
    best_ratio = 0.0
    max_bar_h = max(6, round(h * 0.25))
    for r0, r1 in zip(runs[::2], runs[1::2]):
        bar_h = int(r1 - r0)
        if not (2 <= bar_h <= max_bar_h):
            continue
        col_mask = sat_mask[r0:r1].any(axis=0)
        span = _longest_run(col_mask)
        ratio = span / float(w)
        if ratio >= 0.25 and ratio > best_ratio:
            best_ratio = ratio
    return float(min(best_ratio, 1.5))


def tab_styles(frame: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> list[TabStyle]:
    """Compute per-tab visual style features for a horizontal group of tab boxes (BGR frame)."""
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or not frame.size:
        return []
    height, width = frame.shape[:2]
    styles: list[TabStyle] = []
    for box in boxes:
        x, y, w, h = map(int, box)
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(width, x + max(1, w)), min(height, y + max(1, h))
        crop = frame[y0:y1, x0:x1]
        if crop.size:
            b = crop[:, :, 0].astype(np.float32)
            g = crop[:, :, 1].astype(np.float32)
            r = crop[:, :, 2].astype(np.float32)
            lum = 0.114 * b + 0.587 * g + 0.299 * r
            flat = np.sort(lum.ravel())
            k = max(1, int(round(flat.size * 0.15)))
            ink_dark = float(flat[:k].mean())
            bg_lum = float(np.percentile(flat, 85))
            ink_thresh = min(195.0, bg_lum - 30.0)
            ink_ratio = float((lum < ink_thresh).mean()) if bg_lum > 40.0 else 0.0
        else:
            ink_dark, ink_ratio = 255.0, 0.0

        dx = max(4, round(w * 0.25))
        dy = max(4, round(h * 0.25))
        ex0, ey0 = max(0, x - dx), max(0, y - dy)
        ex1, ey1 = min(width, x + w + dx), min(height, y + h + dy)
        ecrop = frame[ey0:ey1, ex0:ex1].astype(np.float32)
        if ecrop.size:
            max_c = ecrop.max(axis=2)
            min_c = ecrop.min(axis=2)
            sat = (max_c - min_c) / np.maximum(max_c, 1.0)
            fill_sat = float(sat.mean())
            eb, eg, er = ecrop[:, :, 0], ecrop[:, :, 1], ecrop[:, :, 2]
            blue_mask = (eb >= 170.0) & ((eb - er) >= 70.0) & (eg >= 80.0) & ((eb - eg) >= 20.0)
            fill_blue = float(blue_mask.mean())
        else:
            fill_sat, fill_blue = 0.0, 0.0

        underline = _underline_score(frame, (x, y, w, h))
        styles.append(TabStyle(ink_dark, ink_ratio, fill_sat, fill_blue, underline))
    return styles


def selected_by_contrast(
    frame: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    *,
    min_tabs: int = 2,
) -> tuple[int | None, float]:
    """Identify the single visually distinct selected tab in a peer group without absolute thresholds.

    Returns (selected_index, confidence) or (None, 0.0) if ambiguous or indistinguishable.
    """
    if len(boxes) < min_tabs:
        return None, 0.0
    styles = tab_styles(frame, boxes)
    if len(styles) < min_tabs:
        return None, 0.0

    # Solid-pill buttons invert text color (white on blue), so use fill & underline features for pill strips.
    sat_vals = [s.fill_sat for s in styles]
    blue_vals = [s.fill_blue for s in styles]
    pill_group = (max(sat_vals) - min(sat_vals) >= 0.22) or (max(blue_vals) >= 0.25)

    if pill_group:
        feature_specs = (
            ("fill_sat", 1.0),
            ("fill_blue", 1.0),
            ("underline", 1.0),
        )
    else:
        feature_specs = (
            ("ink_dark", -1.0),
            ("ink_ratio", 1.0),
            ("fill_sat", 1.0),
            ("fill_blue", 1.0),
            ("underline", 1.0),
        )

    n = len(styles)
    best_scores = [0.0] * n
    for feat_name, direction in feature_specs:
        values = [getattr(s, feat_name) for s in styles]
        eps = FEATURE_EPS[feat_name]
        mad_limit = PEER_MAD_LIMITS[feat_name]
        for i in range(n):
            others = [values[j] for j in range(n) if j != i]
            med = median(others)
            mad = median([abs(v - med) for v in others])
            if mad > mad_limit:
                continue
            z = direction * (values[i] - med) / (1.4826 * mad + eps)
            if z > best_scores[i]:
                best_scores[i] = float(z)

    prominent = [i for i, score in enumerate(best_scores) if score >= PROMINENCE_THRESHOLD]
    if len(prominent) != 1:
        return None, 0.0
    winner = prominent[0]
    return winner, round(best_scores[winner], 3)


def tab_strip_overflows(frame: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> bool:
    """Detect whether a horizontal tab strip overflows the right edge of the screen."""
    if not boxes or not isinstance(frame, np.ndarray) or frame.ndim != 3 or not frame.size:
        return False
    height, width = frame.shape[:2]
    max_right = max(int(x) + int(w) for x, _, w, _ in boxes)
    if max_right > width * 0.97:
        return True

    pad_y = max(4, round(max(int(h) for _, _, _, h in boxes) * 0.25))
    top = max(0, min(int(y) for _, y, _, _ in boxes) - pad_y)
    bottom = min(height, max(int(y) + int(h) for _, y, _, h in boxes) + pad_y)
    edge_x0 = max(0, int(width * 0.96))
    if bottom <= top or width <= edge_x0:
        return False
    strip = frame[top:bottom, edge_x0:width].astype(np.int16)
    if not strip.size:
        return False
    b, g, r = strip[:, :, 0], strip[:, :, 1], strip[:, :, 2]
    inactive_pill = (b >= 235) & (r >= 210) & (r <= 246) & ((b - r) >= 8) & ((g - r) >= 2)
    active_pill = (b >= 170) & ((b - r) >= 70) & (g >= 80)
    pill_coverage = float((inactive_pill | active_pill).mean())
    return pill_coverage >= 0.15
