"""Choose a gesture start inside the content container, outside interceptors."""


def has_interceptors(snapshot, *, package="com.chaoxing.mobile"):
    return any(node.package == package and node.web and node.visible
               and any(name in node.class_name for name in ("Image", "Video", "SurfaceView", "EditText"))
               for node in snapshot.nodes)


def _obstacle_clearance(width):
    return max(8, round(width * .012))


def gesture_intercepted(snapshot, frame_size, gesture, *, package="com.chaoxing.mobile"):
    """Return True when an interceptor overlaps or tightly flanks the chosen gesture start."""
    if gesture.get("axis", "vertical") != "vertical":
        return False
    width, height = frame_size
    gx = gesture.get("lane", .5) * width
    gy = gesture.get("start", .84) * height
    pad = _obstacle_clearance(width)
    for node in snapshot.nodes:
        if node.package != package or not node.web or not node.visible:
            continue
        if not any(name in node.class_name for name in ("Image", "Video", "SurfaceView", "EditText")):
            continue
        box = snapshot.box(node, frame_size)
        if box is None:
            continue
        ox, oy, ow, oh = box
        if ox - pad < gx < ox + ow + pad and oy - pad < gy < oy + oh + pad:
            return True
    return False


def is_single_screen_snapshot(snapshot, frame_size, *, package="com.chaoxing.mobile"):
    """Return True when the UI tree shows no offscreen web content or a visible next-section footer."""
    if snapshot is None:
        return False
    limit_w, limit_h = snapshot.size if snapshot.size else (frame_size if frame_size else (720, 1280))

    def _on_screen(node):
        if not node.visible:
            return False
        x1, y1, x2, y2 = node.bounds
        return x1 < limit_w and y1 < limit_h and y2 <= limit_h + 8

    if any(n.package == package and _on_screen(n) and n.label == "下一节" for n in snapshot.nodes):
        return True
    web_nodes = [n for n in snapshot.nodes if n.package == package and n.web and (n.label or "Image" in n.class_name)]
    if not web_nodes:
        return False
    return all(_on_screen(n) for n in web_nodes)


def safe_scroll_gesture(snapshot, frame_size, gesture, *, package="com.chaoxing.mobile"):
    if gesture.get("axis", "vertical") != "vertical":
        return dict(gesture)
    width, height = frame_size
    containers, obstacles = [], []
    for node in snapshot.nodes:
        if node.package != package:
            continue
        box = snapshot.box(node, frame_size)
        if box is None:
            continue
        x, y, w, h = box
        if node.scrollable or "WebView" in node.class_name:
            containers.append((x, y, x + w, y + h))
        if node.web and any(name in node.class_name for name in ("Image", "Video", "SurfaceView", "EditText")):
            obstacles.append((x, y, x + w, y + h))
    if not obstacles:
        return dict(gesture)
    if not containers:
        return None
    container = max(containers, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    left, top, right, bottom = container
    margin = _obstacle_clearance(width)
    left, right = max(left + margin, margin), min(right - margin, width - margin)
    top, bottom = max(top + margin, margin), min(bottom - margin, height - margin)
    start, end = gesture.get("start", .84) * height, gesture.get("end", .44) * height
    distance = start - end
    for y in (start, bottom - 1 if distance > 0 else top + 1, (top + bottom) / 2):
        target = y - distance
        if not (top <= y <= bottom and top <= target <= bottom):
            continue
        intervals = [(left, right)]
        for ox1, oy1, ox2, oy2 in obstacles:
            if oy1 - margin <= y <= oy2 + margin:
                remaining = []
                for a, b in intervals:
                    if ox2 + margin <= a or ox1 - margin >= b:
                        remaining.append((a, b))
                    else:
                        if ox1 - margin > a:
                            remaining.append((a, min(b, ox1 - margin)))
                        if ox2 + margin < b:
                            remaining.append((max(a, ox2 + margin), b))
                intervals = remaining
        intervals = [(a, b) for a, b in intervals if b - a >= 8]
        if intervals:
            preferred = gesture.get("lane", .5) * width
            chosen = next(((a, b) for a, b in intervals if a <= preferred <= b), None)
            if chosen:
                x = preferred
            else:
                a, b = max(intervals, key=lambda span: span[1] - span[0])
                x = (a + b) / 2
            return dict(gesture, start=y / height, end=target / height, lane=x / width)
    return None
