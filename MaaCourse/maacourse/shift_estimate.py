"""Fused viewport displacement estimation (phase correlation + text lines + list_shift)."""

from collections import Counter
from dataclasses import dataclass
from statistics import median

import numpy as np

from .device import pixel_roi
from .page_preview import normalize


STATIONARY_PX = 8
AGREE_PX = 6
TEXT_MIN_LEN = 4
TEXT_SINGLE_MIN_LEN = 8
TEXT_INLIER_PX = 6
PHASE_MAX_DX = 12
PHASE_MIN_STD = 3.0
PHASE_MIN_RESPONSE = 8.0
PHASE_HIGH_RESPONSE = 20.0


@dataclass(frozen=True)
class ShiftEstimate:
    value: int | None
    status: str            # "verified" | "stationary" | "unverified"
    methods: dict          # {"phase": (dy, response), "text": (dy, n_lines), "list": dy}
    reason: str = ""


def phase_shift(
    before: np.ndarray,
    after: np.ndarray,
    area: tuple[float, float, float, float],
    masks: tuple[tuple[int, int, int, int], ...] = (),
) -> tuple[int | None, float]:
    """Estimate signed vertical shift (y_before - y_after) via 2D FFT phase correlation.

    Positive dy means content moved UP on screen (scrolled down).
    Negative dy means content moved DOWN on screen (scrolled up).
    Returns (dy, response_ratio) or (None, 0.0) when unreliable.
    """
    if (
        not isinstance(before, np.ndarray)
        or not isinstance(after, np.ndarray)
        or before.ndim != 3
        or after.ndim != 3
        or before.shape != after.shape
    ):
        return None, 0.0
    x, y, w, h = pixel_roi(before, area)
    if w < 32 or h < 32:
        return None, 0.0

    # Extract region as grayscale float32
    crop1 = before[y:y + h, x:x + w].astype(np.float32)
    crop2 = after[y:y + h, x:x + w].astype(np.float32)
    g1 = 0.114 * crop1[:, :, 0] + 0.587 * crop1[:, :, 1] + 0.299 * crop1[:, :, 2]
    g2 = 0.114 * crop2[:, :, 0] + 0.587 * crop2[:, :, 1] + 0.299 * crop2[:, :, 2]

    # Zero-mean before masking dynamic overlays (animations, video posters, floating FABs)
    mean1, mean2 = float(g1.mean()), float(g2.mean())
    g1 = g1 - mean1
    g2 = g2 - mean2
    for mx, my, mw, mh in masks or ():
        lx0 = max(0, int(mx) - x)
        ly0 = max(0, int(my) - y)
        lx1 = min(w, int(mx + mw) - x)
        ly1 = min(h, int(my + mh) - y)
        if lx1 > lx0 and ly1 > ly0:
            g1[ly0:ly1, lx0:lx1] = 0.0
            g2[ly0:ly1, lx0:lx1] = 0.0

    # Downsample by 2x for speed and noise resilience
    d1 = g1[::2, ::2]
    d2 = g2[::2, ::2]
    dh, dw = d1.shape
    if dh < 16 or dw < 16:
        return None, 0.0
    if float(d1.std()) < PHASE_MIN_STD or float(d2.std()) < PHASE_MIN_STD:
        return None, 0.0

    # Apply 2D Hanning window to suppress border leakage
    win_y = np.hanning(dh).astype(np.float32)
    win_x = np.hanning(dw).astype(np.float32)
    window = np.outer(win_y, win_x)
    w1 = d1 * window
    w2 = d2 * window

    f1 = np.fft.rfft2(w1)
    f2 = np.fft.rfft2(w2)
    cross = f1 * np.conj(f2)
    mag = np.abs(cross)
    cps = cross / np.maximum(mag, 1e-8)
    corr = np.fft.irfft2(cps, s=(dh, dw))

    peak_idx = int(np.argmax(corr))
    py, px = divmod(peak_idx, dw)
    peak_val = float(corr[py, px])
    mean_abs = float(np.mean(np.abs(corr)))
    response = peak_val / max(mean_abs, 1e-9)

    # Signed wrapped shift in downsampled coordinates
    sy = py - dh if py > dh // 2 else py
    sx = px - dw if px > dw // 2 else px

    # Reject large horizontal peak (indicates unrelated frame / non-vertical shift)
    if abs(sx) * 2 > PHASE_MAX_DX:
        return None, 0.0

    # Parabolic sub-pixel refinement along vertical axis
    ym1 = float(corr[(py - 1) % dh, px])
    yp1 = float(corr[(py + 1) % dh, px])
    denom = ym1 - 2.0 * peak_val + yp1
    sub_y = 0.5 * (ym1 - yp1) / denom if abs(denom) > 1e-9 else 0.0
    sub_y = max(-0.5, min(0.5, sub_y))

    dy = int(round((sy + sub_y) * 2.0))
    return dy, round(float(response), 2)


def _line_cy(line) -> float:
    box = getattr(line, "box", None)
    if box is None:
        return 0.0
    return float(box[1]) + float(box[3]) / 2.0


def text_shift(lines_before, lines_after) -> tuple[int | None, int]:
    """Estimate signed vertical shift (y_before - y_after) from unique matching OCR text lines."""
    if not lines_before or not lines_after:
        return None, 0

    def index_unique(lines):
        normalized = []
        for line in lines:
            txt = normalize(getattr(line, "text", ""))
            if len(txt) >= TEXT_MIN_LEN:
                normalized.append((txt, _line_cy(line)))
        counts = Counter(txt for txt, _ in normalized)
        return {txt: cy for txt, cy in normalized if counts[txt] == 1}

    before_map = index_unique(lines_before)
    after_map = index_unique(lines_after)
    shared = [(txt, before_map[txt] - after_map[txt]) for txt in before_map if txt in after_map]
    if not shared:
        return None, 0

    if len(shared) >= 2:
        med = median([dy for _, dy in shared])
        inliers = [dy for _, dy in shared if abs(dy - med) <= TEXT_INLIER_PX]
        if len(inliers) >= 2:
            return int(round(median(inliers))), len(inliers)
        # Check if a single long unique line exists among disagreeing lines
        long_matches = [(txt, dy) for txt, dy in shared if len(txt) >= TEXT_SINGLE_MIN_LEN]
        if len(long_matches) == 1:
            return int(round(long_matches[0][1])), 1
        return None, 0

    txt, dy = shared[0]
    if len(txt) >= TEXT_SINGLE_MIN_LEN:
        return int(round(dy)), 1
    return None, 0


def _cached_lines_for_frame(nav, frame):
    if nav is None or frame is None:
        return None
    cache = getattr(nav, "_v3_ocr_cache", None)
    if isinstance(cache, dict) and id(frame) in cache:
        cached_frame, cached_lines = cache[id(frame)]
        if cached_frame is frame:
            return cached_lines
    if getattr(nav, "flow_text_frame", None) is frame:
        return getattr(nav, "flow_text_hits", None)
    return None


def estimate_shift(
    nav,
    before,
    after,
    area: tuple[float, float, float, float],
    direction: int,
    *,
    expected: float | None = None,
    masks: tuple[tuple[int, int, int, int], ...] = (),
    lines: tuple | None = None,
    same_fn=None,
) -> ShiftEstimate:
    """Fuse phase correlation, OCR text-line displacement, and list_shift into a single ShiftEstimate."""
    direction = 1 if direction >= 0 else -1
    is_array = isinstance(before, np.ndarray) and isinstance(after, np.ndarray)

    # 1) Phase correlation
    p_dy, p_resp = phase_shift(before, after, area, masks=masks) if is_array else (None, 0.0)

    # 2) OCR text-line shift (reuses cached OCR lines; never triggers extra OCR calls here)
    if lines is not None:
        l_before, l_after = lines
    else:
        l_before = _cached_lines_for_frame(nav, before)
        l_after = _cached_lines_for_frame(nav, after)
    t_dy, t_n = text_shift(l_before, l_after)

    # 3) Existing list_shift + same_fn auxiliary stationary check
    raw_list = None
    if nav is not None and hasattr(nav, "list_shift"):
        raw_list = nav.list_shift(before, after, area, direction)
    list_signed = (direction * int(raw_list)) if isinstance(raw_list, (int, float)) and raw_list > 0 else None
    same_view = bool(same_fn(nav, before, after, area)) if same_fn is not None and nav is not None else False
    if not same_view and nav is not None and hasattr(nav, "same_list"):
        same_view = bool(nav.same_list(before, after, area) is True)

    methods = {
        "phase": (p_dy, p_resp),
        "text": (t_dy, t_n),
        "list": int(raw_list) if isinstance(raw_list, (int, float)) else (0 if same_view else None),
    }

    # --- Stationary check (eliminates 3-8px deadzone) ---
    phase_stationary = p_dy is not None and abs(p_dy) <= STATIONARY_PX and p_resp >= PHASE_MIN_RESPONSE
    text_stationary = t_dy is not None and abs(t_dy) <= STATIONARY_PX
    list_stationary = same_view or (list_signed is not None and abs(list_signed) <= STATIONARY_PX)
    stationary_votes = int(phase_stationary) + int(text_stationary) + int(list_stationary)

    # If high-confidence text says we moved significantly, do not declare stationary from pixels alone.
    text_moved = t_dy is not None and direction * t_dy > STATIONARY_PX and t_n >= 2
    if not text_moved and (
        stationary_votes >= 2
        or (p_dy is not None and abs(p_dy) <= STATIONARY_PX and p_resp >= PHASE_HIGH_RESPONSE)
        or (same_view and p_dy is None and t_dy is None)
    ):
        return ShiftEstimate(0, "stationary", methods, reason="stationary")

    # If text confidently shows zero shift (|dy| <= 8 with >=2 lines), veto fake pixel shifts.
    if text_stationary and t_n >= 2:
        return ShiftEstimate(0, "stationary", methods, reason="text_stationary_veto")

    # --- Directional displacement candidates (positive in requested direction) ---
    cands: dict[str, int] = {}
    if p_dy is not None and p_resp >= PHASE_MIN_RESPONSE and direction * p_dy > STATIONARY_PX:
        cands["phase"] = int(direction * p_dy)
    if t_dy is not None and direction * t_dy > STATIONARY_PX:
        cands["text"] = int(direction * t_dy)
    if list_signed is not None and direction * list_signed > STATIONARY_PX:
        cands["list"] = int(direction * list_signed)

    if not cands:
        if same_view:
            return ShiftEstimate(0, "stationary", methods, reason="same_view")
        return ShiftEstimate(None, "unverified", methods, reason="no_candidate")

    # Check pairwise consensus within AGREE_PX (6px). Consensus is NEVER vetoed by ratio check.
    names = list(cands)
    if len(names) >= 2:
        best_cluster: list[tuple[str, int]] = []
        for name, val in cands.items():
            cluster = [(k, v) for k, v in cands.items() if abs(v - val) <= AGREE_PX]
            if len(cluster) > len(best_cluster):
                best_cluster = cluster
            elif len(cluster) == len(best_cluster) and len(cluster) >= 2 and expected:
                cur_err = abs(median([v for _, v in cluster]) - expected)
                best_err = abs(median([v for _, v in best_cluster]) - expected)
                if cur_err < best_err:
                    best_cluster = cluster
        if len(best_cluster) >= 2:
            cluster_map = dict(best_cluster)
            if "list" in cluster_map:
                fused = int(cluster_map["list"])
            else:
                fused = int(round(median(cluster_map.values())))
            return ShiftEstimate(fused, "verified", methods, reason="consensus:" + "+".join(k for k, _ in best_cluster))

        # Methods disagree: use expected displacement as tiebreaker (preferring reliable methods).
        if expected and expected > 0:
            plausible = [
                (abs(v - expected), k, v)
                for k, v in cands.items()
                if 0.45 * expected <= v <= 1.60 * expected
            ]
            if plausible:
                plausible.sort(key=lambda item: item[0])
                _, chosen_k, chosen_v = plausible[0]
                return ShiftEstimate(chosen_v, "verified", methods, reason=f"tiebreak:{chosen_k}")
        # If text has >=2 agreeing lines, trust text over disagreeing pixel method.
        if "text" in cands and t_n >= 2:
            return ShiftEstimate(cands["text"], "verified", methods, reason="text_override")
        return ShiftEstimate(None, "unverified", methods, reason="method_conflict")

    # Only a single method produced a directional candidate.
    only_name = names[0]
    only_val = cands[only_name]
    if only_name == "text":
        if t_n >= 2 or t_n == 1:
            return ShiftEstimate(only_val, "verified", methods, reason="single:text")
    elif only_name == "phase":
        if p_resp >= PHASE_HIGH_RESPONSE:
            return ShiftEstimate(only_val, "verified", methods, reason="single:phase_high")
        return ShiftEstimate(None, "unverified", methods, reason=f"phase_low_response:{p_resp}")
    elif only_name == "list":
        # Backward compatibility when phase/text aren't available (e.g. mock frames or flat test strips)
        if p_dy is None and t_dy is None:
            if expected and expected > 0 and not (0.45 * expected <= only_val <= 1.60 * expected):
                return ShiftEstimate(None, "unverified", methods, reason="list_ratio_out_of_range")
            return ShiftEstimate(only_val, "verified", methods, reason="single:list")
        if expected and expected > 0 and 0.45 * expected <= only_val <= 1.60 * expected and not phase_stationary:
            return ShiftEstimate(only_val, "verified", methods, reason="single:list_plausible")
        return ShiftEstimate(None, "unverified", methods, reason="single:list_uncorroborated")

    return ShiftEstimate(None, "unverified", methods, reason="unverified")
