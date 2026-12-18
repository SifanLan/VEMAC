"""Optional read-only task status panel for a live Isaac GUI.

Importing this module does not import Isaac or create a GUI. Construct the panel
only after AppLauncher starts, and call update from the simulator/UI thread.
The panel displays public observations and supplied decision text; it does not
invoke a model, expose unreleased tasks, or control a robot.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any


_MODE_NAMES = {
    "SPLIT": "分体：A、B 独立运行",
    "DOCKING": "合体中：对准、停稳、锁紧",
    "COMBINED": "合体：AB 联合运行",
    "SPLITTING": "分体中：原位解锁、前后移动分离",
}
_SKILL_NAMES = {"navigate": "导航", "inspect": "巡检", "dock": "合体", "split": "分体"}
_STATUS_NAMES = {"SUCCEEDED": "成功", "FAILED": "失败", "TIMEOUT": "超时", "CANCELLED": "已取消"}
_PALETTE = {"text": 0xFFF0ECE6, "muted": 0xFFB3ABA3, "active": 0xFFA7DCAF,
            "accent": 0xFFEACD91, "warning": 0xFF7DB7F0, "error": 0xFF9191F1}


def _short(value: Any, limit: int = 420) -> str:
    text = str(value or "").replace("\x00", "")
    return text if len(text) <= limit else text[:limit - 1] + "…"


def _number(value: Any, digits: int = 1) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{number:.{digits}f}" if math.isfinite(number) else "—"


class MissionDashboard:
    """Small Chinese status panel with no dependency in headless runs."""

    def __init__(self) -> None:
        import omni.ui as ui  # Lazy: unavailable until Isaac starts.

        self._ui = ui
        self._labels: dict[str, Any] = {}
        self._font: dict[str, Any] = {"font_size": 16}
        # A local CJK font avoids missing glyphs in the default Kit Latin font.
        # This is an optional presentation setting, never a runtime dependency.
        for candidate in ("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
                          "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
            if Path(candidate).is_file():
                self._font["font"] = candidate
                break
        self._window = ui.Window("Multi-Agent Mission | 多智能体任务", width=510, height=600)
        with self._window.frame:
            with ui.VStack(spacing=8, margin=12):
                self._label("title", "多机器人协作 · Isaac 实时状态", height=28, color="accent", size=19)
                self._label("time", "仿真时间：等待反馈", height=24)
                self._label("mode", "构型：等待反馈", height=28, color="accent")
                self._label("docking", "接口对接：尚未开始", height=46, color="muted")
                self._label("tasks", "已发布任务：等待反馈", height=24)
                ui.Separator(height=3)
                self._label("A", "A：等待反馈", height=40)
                self._label("B", "B：等待反馈", height=40)
                self._label("AB", "AB：等待反馈", height=40)
                ui.Separator(height=3)
                self._label("result", "最近技能结果：暂无", height=60)
                self._label("reason", "最近协调决策：暂无", height=90)
                self._label("health", "状态：等待首次观测", height=30, color="muted")
                self._label("scope", "位姿来自实时反馈；锁扣与模型切换采用抽象技能。", height=30, color="muted", size=13)

    def _label(self, name: str, text: str, *, height: int, color: str = "text", size: int = 16) -> None:
        self._labels[name] = self._ui.Label(
            text, height=height, word_wrap=True,
            style={**self._font, "font_size": size, "color": _PALETTE[color]},
        )

    def _set(self, name: str, text: str, color: str = "text") -> None:
        label = self._labels[name]
        label.text = text
        label.style = {**self._font, "color": _PALETTE[color]}

    def update(self, obs: dict, last_reason: str = "") -> None:
        """Render a detached public observation; safe to call after close."""
        if self._window is None:
            return
        mode = str(obs.get("mode", ""))
        self._set("time", f"仿真时间：{_number(obs.get('time'))} s    构型版本：{obs.get('epoch', '—')}")
        self._set("mode", "构型：" + _MODE_NAMES.get(mode, mode or "等待反馈"), "accent")
        alignment = obs.get("dock_alignment")
        if mode == "SPLITTING":
            split_job = next((job for job in obs.get("active_jobs", []) if job.get("skill") == "split"), {})
            separation = split_job.get("separation_measurement")
            if separation:
                gap = _number(1000 * separation["surface_gap"])
                distance = _number(separation["root_distance"], 3)
                self._set("docking", f"原位分离：两车间距 {distance} m  ·  接口间隙 {gap} mm\n前车向前、后车向后；拉开并停稳后恢复独立任务", "warning")
            else:
                self._set("docking", "原位解锁：保持当前车身位置与姿态", "warning")
        elif alignment and mode in ("DOCKING", "COMBINED"):
            gap = _number(1000 * alignment["surface_gap"])
            lateral = _number(1000 * alignment["lateral_error"])
            vertical = _number(1000 * alignment["vertical_error"])
            yaw = _number(math.degrees(alignment["yaw_error"]))
            self._set("docking", f"接口间隙 {gap} mm  ·  横向 {lateral} mm  ·  高度差 {vertical} mm\n"
                      f"朝向误差 {yaw}°  ·  {'满足对接条件' if alignment.get('ready') else '继续靠拢与对齐'}",
                      "active" if alignment.get("ready") else "warning")
        else:
            self._set("docking", "接口对接：尚未开始", "muted")
        tasks = obs.get("tasks", [])
        completed = sum(task.get("status") == "done" for task in tasks)
        running = sum(task.get("status") == "active" for task in tasks)
        pending = sum(task.get("status") == "pending" for task in tasks)
        self._set("tasks", f"已发布任务：完成 {completed}/{len(tasks)}    执行 {running}    待办 {pending}")
        jobs = {job.get("id"): job for job in obs.get("active_jobs", [])}
        robots = obs.get("robots", {})
        for actor in ("A", "B", "AB"):
            robot = robots.get(actor, {})
            active = bool(robot.get("active"))
            busy = robot.get("busy")
            if not active:
                state = "物理资源停用" + ("，身份保留" if actor in ("A", "B") else "")
            elif busy:
                job = jobs.get(busy, {})
                skill = _SKILL_NAMES.get(job.get("skill"), job.get("skill", "执行技能"))
                target = job.get("target") or job.get("command", {}).get("task_id")
                state = skill + (f" → {_short(target, 35)}" if target else "")
                if job.get("waiting"):
                    state += "（等待通道）"
            else:
                state = "空闲，保持位置"
            pose = robot.get("pose")
            position = ""
            if active and isinstance(pose, (list, tuple)) and len(pose) >= 2:
                position = f"   x={_number(pose[0], 2)}  y={_number(pose[1], 2)}"
            self._set(actor, f"{actor}：{state}{position}", "active" if active else "muted")
        results = [event for event in obs.get("recent_results", []) if event.get("type") == "skill_result"]
        if results:
            event = results[-1]
            status = event.get("status", "")
            skill = _SKILL_NAMES.get(event.get("skill"), event.get("skill", "技能"))
            self._set("result", f"最近技能结果：{event.get('actor', '')} {skill} · {_STATUS_NAMES.get(status, status)}\n"
                      f"{_short(event.get('reason'), 100)}  ·  t={_number(event.get('time'))} s",
                      "active" if status == "SUCCEEDED" else "warning")
        else:
            self._set("result", "最近技能结果：暂无", "muted")
        self._set("reason", "最近协调决策：\n" + (_short(last_reason) or "暂无"))
        error = obs.get("fatal_error")
        if error:
            self._set("health", "运行停止：" + _short(error, 110), "error")
        else:
            self._set("health", "状态：实时反馈已接入", "active")

    def close(self) -> None:
        """Destroy the optional panel before shutting down the Isaac app."""
        if self._window is not None:
            self._window.destroy()
            self._window = None
            self._labels.clear()
