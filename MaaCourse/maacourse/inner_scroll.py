"""Scroll a clipped inner container when the outer chapter page cannot move."""

INNER_SCROLL_LIMIT = 30
MIN_BAND_HEIGHT = .12


def clipped_band(frame, blocks, tolerance):
    """Return the vertical band of a block clipped by the viewport bottom, if any.

    Embedded viewers and nested scroll areas keep their own scroll position, so
    the chapter page stops moving while the block still hides content below the
    fold. Only a block that visibly continues past the bottom edge qualifies.
    """
    height = frame.shape[0]
    for block in sorted(blocks, key=lambda item: item.y):
        spans = [span for span in (getattr(block, "anchor_span", None),
                                   getattr(block, "poster_span", None)) if span]
        if not spans:
            continue
        start = min(span[0] for span in spans)
        end = max(span[1] for span in spans)
        if block.y >= height * .82 or start >= height - 40 or end < height - 24 - tolerance:
            continue
        return start, end
    return None


def scroll_inner(nav, frame, band, area):
    """Drag inside the clipped band and measure the inner content shift.

    Returns ``(frame, shift)``; a zero shift means the container did not move and
    the caller may treat the page as finished.
    """
    height = frame.shape[0]
    top = max(int(band[0]) + 12, 0)
    bottom = height - 10
    if bottom - top < height * MIN_BAND_HEIGHT:
        return frame, 0
    after = nav.scroll(frame, start=bottom / height, end=top / height, settle=.55)
    region = (area[0], top / height, area[2], (bottom - top) / height)
    shift = nav.list_shift(frame, after, region, 1)
    if not shift or shift <= 8:
        return frame, 0
    return after, shift