from dataclasses import replace

from .navigation import AppUnexpectedExit, PLAYBACK_STALL_SECONDS, VideoLoadFailed, VideoStateUnknown
from .player import CONTROL_VISIBLE_SECONDS, PROBE_INTERVAL, Controls, Playback, estimated_position, format_time


STATE_TEXT = {
    Playback.INITIALIZING: "播放器正在加载",
    Playback.PLAYING: "正在播放",
    Playback.PAUSED: "视频已暂停，等待继续播放",
    Playback.BUFFERING: "视频正在缓冲",
    Playback.ENDED: "检测到视频自然结束",
    Playback.INTERRUPTED: "检测到播放器弹窗或面板，等待处理",
    Playback.ERROR: "学习通播放器提示视频、测验题加载或进度记录失败",
    Playback.UNKNOWN: "暂时无法确认播放器状态",
    Playback.LEFT: "已离开播放器",
}


def monitor_playback(nav, record, anchor=None, *, playback_logs=True):
    monitor = nav.current_player_monitor()
    last_probe = last_logged = nav.clock()
    last_progress = last_probe
    last_timing = last_timing_at = stationary_since = buffering_since = ending_since = None
    last_key = Playback.PLAYING if anchor else None
    recorded_timing = anchor is not None
    while True:
        nav.ready()
        activity = nav.foreground_activity()
        frame = nav.capture()
        nav.check_player_departure(activity)
        observation = monitor.observe(frame, activity)
        if not observation.end_hint and nav.resume_paused_after_retry(frame, observation):
            nav.pause(0.6)
            continue
        now = nav.clock()
        state = observation.state
        reading = observation
        recorded_state = state
        has_timing = observation.has_timing
        timing = (observation.position, observation.duration) if has_timing else None
        if has_timing:
            if timing != last_timing or now - last_timing_at > PROBE_INTERVAL + CONTROL_VISIBLE_SECONDS:
                stationary_since = now
            last_timing, last_timing_at = timing, now
        if not observation.buffering:
            buffering_since = None
        elif buffering_since is None:
            buffering_since = now
        if has_timing:
            anchor = (observation.position, observation.duration, now) if state == Playback.PLAYING else None
        elif state in {Playback.PLAYING, Playback.UNKNOWN}:
            if anchor and now - anchor[2] <= PROBE_INTERVAL + CONTROL_VISIBLE_SECONDS:
                position, duration, sampled_at = anchor
                reading = replace(observation, position=estimated_position(position, duration, now - sampled_at),
                                  duration=duration)
                recorded_state = "playing_estimated"
        else:
            anchor = None

        if recorded_state != last_key or (has_timing and (not recorded_timing or now - last_logged >= PROBE_INTERVAL)):
            text = "正在播放（进度预估）" if recorded_state == "playing_estimated" else STATE_TEXT[state]
            if reading.position is not None and reading.duration is not None:
                text += f" {format_time(reading.position)} / {format_time(reading.duration)}"
            elif observation.controls == Controls.HIDDEN:
                text += "（控件已隐藏）"
            record(recorded_state, text, reading,
                        publish=playback_logs or recorded_state not in {Playback.PLAYING, "playing_estimated"})
            recorded_timing |= has_timing
            last_key, last_logged = recorded_state, now
        if state in {Playback.ENDED, Playback.LEFT, Playback.ERROR}:
            return frame, state
        near_end = has_timing and 0 <= observation.duration - observation.position <= 2
        required = getattr(nav.active_video, "completion_fraction", None)
        meets_requirement = (isinstance(required, (int, float)) and has_timing and observation.duration > 0
                             and observation.position >= required * observation.duration
                             and not observation.advanced)
        if (not observation.motion and (state == Playback.PAUSED and (near_end or observation.end_hint)
                or state in {Playback.PAUSED, Playback.UNKNOWN, Playback.PLAYING} and meets_requirement)):
            if ending_since is None:
                ending_since = now
            delay = 8 if meets_requirement and not (near_end or observation.end_hint) else CONTROL_VISIBLE_SECONDS
            if now - ending_since >= delay and nav.active_video is not None:
                message = ("视频达到本条目观看条件并停滞，正在核对原任务点" if delay == 8
                           else "播放器停在末尾，正在核对原视频任务点")
                record("checking", message)
                return frame, Playback.ENDED
        else:
            ending_since = None
        if observation.advanced or (state == Playback.PLAYING and observation.motion):
            last_progress = now
        elif now - last_progress >= PLAYBACK_STALL_SECONDS:
            if (nav.active_video is not None and last_timing
                    and now - last_timing_at <= PROBE_INTERVAL + CONTROL_VISIBLE_SECONDS
                    and 0 <= last_timing[1] - last_timing[0] <= 2
                    and state in {Playback.PAUSED, Playback.UNKNOWN}):
                record("checking", "播放已接近结束，正在核对原视频任务点")
                return frame, Playback.ENDED
            buffering = buffering_since is not None and now - buffering_since >= CONTROL_VISIBLE_SECONDS
            stationary = has_timing and now - stationary_since >= CONTROL_VISIBLE_SECONDS
            if buffering or stationary or state == Playback.INTERRUPTED:
                reason = ("持续缓冲" if buffering else "画面持续被未知界面遮挡"
                          if state == Playback.INTERRUPTED else "播放进度停滞")
                raise VideoLoadFailed(f"播放器{reason}超过 {PLAYBACK_STALL_SECONDS} 秒")
            raise VideoStateUnknown("长时间未能核实播放进度。已保留当前播放器，请核对")
        probed_at = nav.probe_player_controls(frame, observation, last_probe)
        nav.pause(0.6 if probed_at != last_probe or observation.controls == Controls.VISIBLE else 1.4)
        last_probe = probed_at


def monitor_with_recovery(nav, record, observe):
    while nav.completed_video_frame is None:
        try:
            frame, state = observe()
        except (AppUnexpectedExit, VideoLoadFailed) as error:
            if getattr(nav, "manifest_execution", False) is True:
                raise
            record("retrying", str(error))
            nav.recover_video(error)
        else:
            if state != Playback.ERROR:
                return frame, state
            record("retrying", "正在恢复当前视频")
            nav.retry_active_video(frame)
    return nav.completed_video_frame, None


def verify_opened_video(nav, observe=None):
    if observe is None:
        def record(_state, message, _observation=None, *, publish=True):
            if publish:
                nav.report(message)

        def observe():
            return monitor_with_recovery(nav, record, lambda: monitor_playback(nav, record))

    while True:
        frame, state = observe()
        if nav.completed_video_frame is not None:
            frame = nav.completed_video_frame
            break
        target = nav.active_video
        if state == Playback.ENDED:
            activity = nav.foreground_activity()
            if activity and activity.startswith(f"{nav.app_package}/"):
                frame = nav.capture()
                if nav.video_load_error(frame):
                    nav.retry_active_video(frame)
                    continue
                if activity.endswith(nav.player_activity):
                    nav.send_back()
        frame = nav.confirm_completed_video(target, frame)
        break
    return frame
