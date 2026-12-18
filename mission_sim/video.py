"""Stream real simulator RGB frames to a browser-compatible MP4.

The recorder never steps or renders the simulator. Its caller captures a frame
at the first physics tick at/after each sampling deadline. Media timestamps use
simulation seconds, so slow rendering or a waiting model does not create a
wall-clock gap in the movie. A final still may occupy up to two frame periods.
"""
from __future__ import annotations

import json
import hashlib
import math
from pathlib import Path
import re
import shutil
import subprocess


class SimulationVideoRecorder:
    def __init__(self, directory: str | Path, *, width: int, height: int,
                 fps: float = 10.0, sim_start: float = 0.0,
                 encoder: str | None = None, stream_name: str = "",
                 identity: dict | None = None):
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("video fps must be finite and positive")
        if not math.isfinite(sim_start):
            raise ValueError("video start time must be finite")
        if any(not isinstance(value, int) or value <= 0 or value % 2 for value in (width, height)):
            raise ValueError("H.264 width and height must be positive even integers")
        if stream_name and re.fullmatch(r"[a-z][a-z0-9_]*", stream_name) is None:
            raise ValueError("Video stream name must be a simple lowercase identifier")
        executable = encoder or shutil.which("ffmpeg")
        if executable is None:
            try:
                import imageio_ffmpeg
                executable = imageio_ffmpeg.get_ffmpeg_exe()
            except ImportError as exc:
                raise RuntimeError("Video recording needs ffmpeg or imageio-ffmpeg") from exc
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        suffix = f"_{stream_name}" if stream_name else ""
        self.path = self.directory / f"simulation{suffix}.mp4"
        self.partial_path = self.directory / f"simulation{suffix}.partial.mp4"
        self.metadata_path = self.directory / f"video{suffix}.json"
        self.encoder_log_path = self.directory / f"video{suffix}_encoder.log"
        self.identity = dict(identity or {})
        self.width, self.height, self.fps = width, height, float(fps)
        self.keyframe_interval_frames = max(1, round(self.fps * 2))
        self.container_movflags = "+frag_keyframe+empty_moov+default_base_moof"
        self.sim_start = float(sim_start)
        self.capture_times: list[float] = []
        self.capture_physics_ticks: list[int] = []
        self.capture_isaac_times: list[float] = []
        self.closed = False
        self._log = self.encoder_log_path.open("wb")
        command = [str(executable), "-hide_banner", "-loglevel", "error", "-y",
                   "-f", "rawvideo", "-pixel_format", "rgb24",
                   "-video_size", f"{width}x{height}", "-framerate", f"{fps:.12g}",
                   "-i", "pipe:0", "-an", "-c:v", "libx264", "-preset", "ultrafast",
                   "-crf", "23", "-pix_fmt", "yuv420p",
                   "-g", str(self.keyframe_interval_frames),
                   # Write initialization metadata up front and independent
                   # fragments instead of depending on a final moov at close.
                   "-movflags", self.container_movflags,
                   "-threads", "2", str(self.partial_path)]
        try:
            self._process = subprocess.Popen(command, stdin=subprocess.PIPE,
                                             stdout=subprocess.DEVNULL, stderr=self._log)
        except Exception:
            self._log.close()
            raise

    @property
    def frame_count(self) -> int:
        return len(self.capture_times)

    @property
    def next_time(self) -> float:
        return self.sim_start + self.frame_count / self.fps

    def due(self, sim_time: float) -> bool:
        return not self.closed and float(sim_time) + 1e-9 >= self.next_time

    def append(self, sim_time: float, rgb: bytes, *, final: bool = False,
               physics_tick: int | None = None, isaac_time: float | None = None) -> None:
        """Append one captured frame, rejecting skipped regular deadlines.

        ``final`` permits one final still between scheduled sample times. It is
        appended after the last regular frame, never used to fill missing past
        frames. Capture times are saved to make sampling error auditable.
        """
        stamp = float(sim_time)
        if self.closed:
            raise RuntimeError("Video recorder is closed")
        if not math.isfinite(stamp) or stamp < self.sim_start:
            raise ValueError("Video timestamp must be finite and at/after the start")
        if self.capture_times and stamp < self.capture_times[-1] - 1e-9:
            raise ValueError("Video timestamps must be nondecreasing")
        if not final:
            if not self.due(stamp):
                raise ValueError("Video frame precedes its sampling deadline")
            if stamp >= self.next_time + 1 / self.fps - 1e-9:
                raise ValueError("Missed video frame deadline; refusing to invent past frames")
        if len(rgb) != self.width * self.height * 3:
            raise ValueError("Video RGB frame has incorrect byte length")
        if (physics_tick is None) != (isaac_time is None):
            raise ValueError("Video physics tick and Isaac timestamp must be supplied together")
        if physics_tick is not None:
            if (isinstance(physics_tick, bool) or not isinstance(physics_tick, int) or physics_tick < 0
                    or not math.isfinite(isaac_time)):
                raise ValueError("Video physics tick and Isaac timestamp must be finite and valid")
            if len(self.capture_physics_ticks) != self.frame_count:
                raise ValueError("Video physics clock trace must cover every frame")
            if self.capture_physics_ticks and physics_tick < self.capture_physics_ticks[-1]:
                raise ValueError("Video physics ticks must be nondecreasing")
        elif self.capture_physics_ticks:
            raise ValueError("Video physics clock trace must cover every frame")
        if self._process.poll() is not None:
            raise RuntimeError(f"Video encoder exited early; see {self.encoder_log_path.name}")
        try:
            self._process.stdin.write(rgb)
        except (OSError, BrokenPipeError) as exc:
            raise RuntimeError(f"Video encoder write failed; see {self.encoder_log_path.name}") from exc
        self.capture_times.append(stamp)
        if physics_tick is not None:
            self.capture_physics_ticks.append(physics_tick)
            self.capture_isaac_times.append(float(isaac_time))

    def close(self, sim_end: float, *, completed: bool = False) -> dict | None:
        """Finalize even a stopped mission; publish metadata only for valid MP4."""
        if self.closed:
            return None
        self.closed = True
        write_error = None
        try:
            try:
                self._process.stdin.close()
            except OSError as exc:
                write_error = exc
            try:
                result = self._process.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=10)
                raise RuntimeError("Video encoder did not finish within 60 seconds")
        finally:
            self._log.close()
        if not self.frame_count:
            self.partial_path.unlink(missing_ok=True)
            return None
        if result or write_error:
            raise RuntimeError(f"Video encoder failed; see {self.encoder_log_path.name}") from write_error
        self.partial_path.replace(self.path)
        digest = hashlib.sha256()
        with self.path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        end = max(self.capture_times[-1], float(sim_end))
        metadata = {
            **self.identity,
            "path": self.path.name, "source": "live_recording", "fps": self.fps,
            "sha256": digest.hexdigest(),
            "container": "fragmented_mp4",
            "container_movflags": self.container_movflags,
            "keyframe_interval_frames": self.keyframe_interval_frames,
            "fragmentation": "video_keyframes_at_up_to_approximately_two_second_intervals",
            "interruption_scope": "completed_fragments_may_remain_readable; final_incomplete_fragment_not_guaranteed",
            "width": self.width, "height": self.height,
            "sim_start": self.sim_start, "sim_end": end,
            "duration": self.frame_count / self.fps, "frame_count": self.frame_count,
            "time_mapping": "simulation_seconds",
            "final_frame_media_time": (self.frame_count - 1) / self.fps,
            "capture_times": self.capture_times,
            "recording_finalized": True,
            "mission_completed": bool(completed),
            "completed": bool(completed),
            "description": "Isaac 实时物理运行中的全景相机录像；按仿真时间采样，包含最后一帧停留，不含任务开始前的站稳预热。",
        }
        if self.capture_physics_ticks:
            metadata.update(capture_physics_ticks=self.capture_physics_ticks,
                            capture_isaac_times=self.capture_isaac_times)
        temporary = self.metadata_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        temporary.replace(self.metadata_path)
        return metadata


def capture_cameras_rgb(sim, cameras, dt: float = 0.0) -> dict[str, bytes]:
    """Render every presentation camera together at one unchanged physics tick."""
    import torch

    if not cameras:
        return {}
    before = float(sim.current_time)
    with torch.inference_mode():
        sim.render()
        for camera in cameras.values():
            camera.update(dt, force_recompute=True)
        result = {}
        for name, camera in cameras.items():
            pixels = camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3]
            result[name] = pixels.astype("uint8", copy=False).tobytes()
    if abs(float(sim.current_time) - before) > 1e-9:
        raise RuntimeError("Video rendering unexpectedly advanced the physics clock")
    return result


def capture_camera_rgb(sim, camera, dt: float = 0.0) -> bytes:
    """Render once and read one RGB sensor without advancing physics time."""
    return capture_cameras_rgb(sim, {"camera": camera}, dt)["camera"]


def capture_video_streams(sim, cameras, recorders, sim_time, *, physics_tick,
                          dt=0., final=False):
    """Capture aligned streams once; never step physics or fill missed frames."""
    if cameras.keys() != recorders.keys():
        raise ValueError("Video cameras and recorders must have matching stream identities")
    clocks = {(recorder.frame_count, recorder.fps, recorder.sim_start)
              for recorder in recorders.values()}
    if len(clocks) > 1:
        raise RuntimeError("Video stream sampling clocks diverged")
    isaac_time = float(sim.current_time)
    frames = capture_cameras_rgb(sim, cameras, dt)
    for name, recorder in recorders.items():
        recorder.append(sim_time, frames[name], final=final,
                        physics_tick=physics_tick, isaac_time=isaac_time)


def close_video_streams(recorders, sim_end, *, completed=False):
    """Attempt every encoder close even when another stream fails to finalize."""
    metadata, errors = {}, {}
    for name, recorder in recorders.items():
        try:
            result = recorder.close(sim_end, completed=completed)
            if result is not None:
                metadata[name] = result
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {exc}"
    return metadata, errors
