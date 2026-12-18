"""Bounded display recordings of already filtered, measured RGB-D map points.

This writer has no sensor, scene, map reconstruction, or agent interface. Each
line is one acquisition; playback must admit only lines whose time <= cursor.
"""
from __future__ import annotations

import json
import math
import numbers
import os
from pathlib import Path


class PointCloudRecorder:
    def __init__(self, output_dir, *, voxel_size_m=0.1, max_points_per_frame=2000,
                 display_max_points=60000):
        if not math.isfinite(voxel_size_m) or not .08 <= voxel_size_m <= .10:
            raise ValueError("Display pointcloud voxel must be between 0.08 and 0.10 metres")
        if type(max_points_per_frame) is not int or not 1 <= max_points_per_frame <= 2000:
            raise ValueError("Display cloud frame limit must be in [1, 2000]")
        if type(display_max_points) is not int or not 1 <= display_max_points <= 60000:
            raise ValueError("Display cloud accumulation limit must be in [1, 60000]")
        self.directory = Path(output_dir) / "pointcloud"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.data_path = self.directory / "frames.jsonl"
        self.manifest_path = self.directory / "manifest.json"
        # Mixing another episode into this stream would reveal old geometry.
        with self.data_path.open("x", encoding="utf-8"):
            pass
        self.voxel_size_m = float(voxel_size_m)
        self.max_points_per_frame = max_points_per_frame
        self._seen = set()
        self._last_time = None
        self._manifest = {
            "schema_version": 1, "kind": "incremental_measured_rgbd_pointcloud",
            "data_file": "frames.jsonl", "frame": "map", "units": "m",
            "point_layout": "points is Nx3 XYZ", "voxel_size_m": self.voxel_size_m,
            "per_frame_max_points": max_points_per_frame, "display_max_points": display_max_points,
            "coordinate_precision_m": .001, "source": "onboard_rgbd_backprojection_after_measured_robot_exclusion",
            "sampling": "first_actual_return_per_frame_voxel_then_even_index_subsample",
            "time_semantics": "original_sensor_acquisition_mission_seconds_unchanged",
            "replay_rule": "Only use batches with time <= playback cursor; rebuild on backward seek. Never seed from a final cloud.",
            "display_limit_policy": "Consumer caps accumulated visible points; stream keeps each sampled acquisition for current-frame replay.",
            "scope": "sampled_visible_returns_only; ideal_common_map_localization; not_SLAM_or_complete_geometry",
            "robot_returns": "source already removes measured body and peer envelopes; no surfaces synthesized behind masks",
            "raw_cloud_in_agent_input": False, "scene_mesh_or_full_map_truth_used": False,
            "storage": "append_each_batch_and_atomic_manifest; ignore an incomplete final JSONL line after abrupt termination",
            "frames": 0, "recorded_points": 0, "input_points": 0,
            "first_time": None, "last_time": None, "actors": {}, "recording_error": None,
        }
        self._write_manifest()

    def _write_manifest(self):
        temporary = self.manifest_path.with_suffix(".json.tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(self._manifest, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
            stream.flush()
        os.replace(temporary, self.manifest_path)

    def record(self, frame, points_map, *, source_counts=None):
        identifier, actor = frame.get("id"), frame.get("actor")
        carrier, epoch, timestamp = frame.get("carrier", actor), frame.get("epoch"), frame.get("time")
        if not all(isinstance(value, str) and value for value in (identifier, actor, carrier)):
            raise ValueError("Pointcloud acquisition needs evidence, actor and carrier identities")
        if frame.get("frame") != "map" or type(epoch) is not int or epoch < 0:
            raise ValueError("Pointcloud acquisition needs map coordinates and a nonnegative epoch")
        if isinstance(timestamp, bool) or not isinstance(timestamp, numbers.Real) or not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError("Pointcloud acquisition time must be finite and nonnegative")
        if identifier in self._seen:
            return None
        if self._last_time is not None and timestamp < self._last_time:
            raise ValueError("Pointcloud acquisition time moved backwards")
        voxels, input_count, finite_count = {}, 0, 0
        for point in points_map:
            input_count += 1
            if (not isinstance(point, (list, tuple)) or len(point) != 3
                    or any(isinstance(v, bool) or not isinstance(v, numbers.Real) or not math.isfinite(v) for v in point)):
                continue
            finite_count += 1
            key = tuple(math.floor(float(value) / self.voxel_size_m) for value in point)
            if key not in voxels:
                voxels[key] = [round(float(value), 3) for value in point]
        points = list(voxels.values())
        if len(points) > self.max_points_per_frame:
            points = [points[i * len(points) // self.max_points_per_frame]
                      for i in range(self.max_points_per_frame)]
        record = {
            "schema_version": 1, "evidence_id": identifier, "actor": actor, "carrier": carrier,
            "epoch": epoch, "frame": "map", "units": "m", "time": float(timestamp),
            "points": points, "voxel_size_m": self.voxel_size_m,
            "counts": {"input_points": input_count, "finite_points": finite_count,
                       "voxel_points": len(voxels), "recorded_points": len(points),
                       "excluded_robot_points": int((source_counts or {}).get("excluded_points", 0))},
        }
        with self.data_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
            stream.flush()
        self._seen.add(identifier)
        self._last_time = float(timestamp)
        self._manifest["frames"] += 1
        self._manifest["recorded_points"] += len(points)
        self._manifest["input_points"] += input_count
        if self._manifest["first_time"] is None:
            self._manifest["first_time"] = float(timestamp)
        self._manifest["last_time"] = float(timestamp)
        statistics = self._manifest["actors"].setdefault(actor, {"frames": 0, "recorded_points": 0})
        statistics["frames"] += 1
        statistics["recorded_points"] += len(points)
        self._write_manifest()
        return record

    def mark_failed(self, error):
        """Keep display I/O failure separate from the sensing/control path."""
        self._manifest["recording_error"] = str(error)
        try:
            self._write_manifest()
        except OSError:
            pass
