import argparse
import sys
from contextlib import closing
from sqlite3 import Error as DatabaseError


def main():
    parser = argparse.ArgumentParser(description="MaaCourse 学习通课程导航")
    parser.add_argument("command", nargs="?", default="gui",
                        choices=("gui", "devices", "run", "watch", "scan", "back", "history", "check-document", "view-documents", "inspect-ui"))
    parser.add_argument("--output", help="inspect-ui 输出 JSON 路径，同时保存 XML 和截图")
    parser.add_argument("--adb", help="adb.exe 路径")
    parser.add_argument("--serial", help="ADB 设备序列号")
    parser.add_argument("--chapter", help="指定章节（例如 1.1）")
    parser.add_argument("--document-tab", choices=("both", "handout", "courseware"), default="both",
                        help="view-documents 要查看的文档标签（默认同时查看讲义和课件）")
    parser.add_argument("--course-config", help="课程 JSON 路径（默认使用 config/course.json）")
    parser.add_argument("--include-done", action="store_true", help="只读扫描时包含已完成章节")
    parser.add_argument("--record", choices=("off", "on_failure", "always"),
                        help="扫描录像模式（优先于设置项 scan_recording）")
    args = parser.parse_args()
    if args.command == "view-documents" and not args.chapter:
        parser.error("view-documents 需要用 --chapter 指定章节")
    try:
        from maacourse.adapters import get_adapter
        from maacourse.device import MaaDevice, find_devices

        if args.command == "gui":
            from src.gui.main_window import run_gui
            run_gui(args.adb, args.serial, args.course_config)
        elif args.command == "devices":
            for device in find_devices(args.adb):
                print(f"{device.address}\t{device.adb_path}")
        elif args.command == "inspect-ui":
            from datetime import datetime
            from pathlib import Path
            from PIL import Image
            from maacourse.device import RUNTIME, CourseError
            from maacourse.ui_tree import UITreeProvider
            from maacourse.chapter_manifest import build_manifest
            from src.core.settings import write_json

            output = Path(args.output) if args.output else RUNTIME / "uitree" / (datetime.now().strftime("%Y%m%d-%H%M%S") + ".json")
            if output.suffix.lower() != ".json":
                parser.error("inspect-ui 的 --output 必须为 .json 文件，XML 和 PNG 将使用同名文件")
            with closing(MaaDevice.connect(args.adb, args.serial)) as device, device.control_session():
                provider = UITreeProvider(device.read_ui_tree)
                snapshot = provider.snapshot(args.chapter or "manual-inspection", force=True)
                if snapshot is None:
                    raise CourseError(f"节点读取不可用：{provider.last_error}")
                frame = device.screenshot()
                manifest = build_manifest(snapshot)
                write_json(output, manifest.to_dict() | {"display_size": snapshot.size})
                output.with_suffix(".xml").write_text(snapshot.xml, encoding="utf-8")
                Image.fromarray(frame[:, :, ::-1]).save(output.with_suffix(".png"))
                print(f"{len(snapshot.nodes)} 个节点，{len(manifest.items)} 项内容，{manifest.task_points} 个任务点，"
                      f"{len(manifest.questions)} 道题。已保存：{output}")
        elif args.command == "history":
            from maacourse.progress import ProgressHistory
            for utc, device, chapter, _, message in ProgressHistory().recent(args.serial):
                print(f"{utc}\t{device}\t{chapter or '—'}\t{message}")
        else:
            from maacourse.course import load_course, require_automation
            from maacourse.device import RUNTIME
            from maacourse.progress import ProgressHistory, ReviewRequired
            from maacourse.scan_recorder import ScanRecorder
            from src.core.settings import Settings

            record_mode = args.record or Settings(RUNTIME)["scan_recording"]
            adapter = get_adapter(args.course_config)
            require_automation(load_course(args.course_config))
            device = MaaDevice.connect(args.adb, args.serial, resources=adapter.resources)
            try:
                with closing(device), device.control_session():
                    navigation = adapter.navigation(device, report=lambda text: print(text, flush=True),
                                                    course_path=args.course_config)
                    navigation.recorder = ScanRecorder(record_mode, RUNTIME / "recordings")
                    if args.command == "back":
                        navigation.back()
                    elif args.command == "check-document":
                        from maacourse.document import verify_document
                        verify_document(navigation)
                        print("已确认 PDF 阅读器显示正文")
                    elif args.command == "view-documents":
                        from maacourse.document import DOCUMENT_TABS, view_chapter_documents
                        tabs = tuple(DOCUMENT_TABS) if args.document_tab == "both" else (args.document_tab,)
                        navigation.progress_history = ProgressHistory()
                        view_chapter_documents(navigation, args.chapter, tabs)
                    elif args.command == "scan":
                        return run_readonly_scan(navigation, chapter_id=args.chapter, include_done=args.include_done)
                    elif args.command == "watch":
                        from maacourse.session import LearningSession
                        if LearningSession(navigation).run(args.chapter) == "needs_review":
                            return 2
                    else:
                        navigation.progress_history = ProgressHistory()
                        navigation.open_next_video(args.chapter)
            except ReviewRequired as error:
                print(error, file=sys.stderr)
                return 2
    except KeyboardInterrupt:
        return 130
    except ModuleNotFoundError as error:
        print(f"缺少模块 {error.name}。请先运行 python -m pip install -r requirements.txt", file=sys.stderr)
        return 1
    except (RuntimeError, OSError, ValueError, DatabaseError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


def run_readonly_scan(navigation, *, chapter_id=None, include_done=False):
    from uuid import uuid4
    from maacourse.chapter_scan import read_only_scan_chapter
    from maacourse.navigation import NoPendingChapter, VideoIdentityUnknown
    from maacourse.progress import ProgressHistory

    navigation.read_only = True
    navigation.progress_history = ProgressHistory()
    run_id = uuid4().hex[:12]
    navigation.run_id = run_id
    scanned = set()
    any_review = False

    def format_line(summary):
        dirs = ", ".join(str(path) for path in summary["recording_dirs"]) or "—"
        print(
            f"chapter={summary['chapter']} found={summary['found']} unknown={summary['unknown']} "
            f"scan_frames={summary['scan_frames']} needs_review={summary['needs_review']} "
            f"end_evidence={summary['end_evidence'] or 'none'} elapsed={summary['elapsed']:.2f}s "
            f"recordings={dirs}",
            flush=True,
        )

    if chapter_id:
        cid, details = navigation.open_chapter(chapter_id)
        summary = read_only_scan_chapter(navigation, cid, details, run_id=run_id)
        format_line(summary)
        return 2 if summary["needs_review"] or summary["errors"] else 0

    activity = navigation.foreground_activity()
    source = navigation.launch_app() if activity and not activity.startswith(f"{navigation.app_package}/") else navigation.locate_course_start()
    directory = navigation.load_course_chapters(*source, retry=False)
    while True:
        try:
            entry = navigation.find_chapter(
                directory, None, skip_chapters=frozenset(scanned), pending_only=not include_done
            )
        except (NoPendingChapter, VideoIdentityUnknown):
            break
        cid = entry.chapter_id
        scanned.add(cid)
        navigation.active_chapter = cid
        details = navigation.load_chapter(entry, retry=False, pending_only=False)
        summary = read_only_scan_chapter(navigation, cid, details, run_id=run_id)
        format_line(summary)
        if summary["needs_review"] or summary["errors"]:
            any_review = True
        directory = navigation.return_to_chapters()
    return 2 if any_review else 0


if __name__ == "__main__":
    sys.exit(main())
