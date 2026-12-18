"""Onboard observations from the *current* articulated Isaac scene.

This adapter supplies ideal collision-ray ranges and rendered pinhole RGB-D.
It does not read scenario obstacle coordinates, task labels, or future events.
Rays originate at each measured robot body, stop at the nearest collision,
mask self-occluded rays, and explicitly preserve no-return measurements.  This is a small
research sensor model, not a MID360 / D435i device or noise calibration.

Construct ``OnboardSensors(sim, scene_meta, output_dir, config)`` after scene
creation and before ``sim.reset()``.  RGB-D needs AppLauncher enable_cameras;
SimulationCfg must set ``enable_scene_query_support=True`` for all sensor modes.
``capture`` must run on the simulation thread, after reset and state updates.
It renders without advancing physics.  No Isaac imports happen on import, so
the pose and self-filter contracts can be tested on a normal Python process.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

from .docking_geometry import _mul, _rotate, _state_pose, load_docking_geometry


DEFAULT_CONFIG = {
    "rgb": True,
    "width": 320,
    "height": 240,
    "azimuth_samples": 72,
    "temporal_azimuth_phase": False,
    "elevation_degrees": [0.0, -8.0, -25.0, -45.0],
    "max_range": 5.0,
    "min_range": 0.035,
    "lidar_profile": "research_floor_rays",
    "lidar_offset": [0.0, 0.0, 0.25],
    "lidar_mount_quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
    "camera_offset": [0.10, 0.0, 0.25],
    "camera_pitch_degrees": 12.0,
    "horizontal_fov_degrees": 75.0,
    "render_passes": 2,
}

MID360_IDEAL_ELEVATIONS = tuple(-7.0 + 59.0 * index / 11 for index in range(12))


def rtx_intrinsics_for_integer_pixels(renderer_matrix):
    """Convert RTX pixel-corner K to the integer-centre image convention.

    RTX samples pixel (u,v) at raster (u+.5,v+.5). Consumers of saved arrays
    use the pixel index itself, including RGB marker centroids and depth
    backprojection, so shift the principal point by -.5 in both axes. Focal
    lengths and camera pose are unchanged. Keep generic camera consumers free
    of renderer-specific offsets by making this conversion at acquisition.
    """
    if (not isinstance(renderer_matrix, (list, tuple)) or len(renderer_matrix) != 3
            or any(not isinstance(row, (list, tuple)) or len(row) != 3 for row in renderer_matrix)):
        raise ValueError("Renderer camera K must be a finite 3x3 matrix")
    matrix = [[float(value) for value in row] for row in renderer_matrix]
    if (not all(math.isfinite(value) for row in matrix for value in row)
            or matrix[0][0] <= 0 or matrix[1][1] <= 0 or matrix[2] != [0., 0., 1.]):
        raise ValueError("Renderer camera K must be a valid pinhole matrix")
    matrix[0][2] -= .5
    matrix[1][2] -= .5
    return matrix


def _finite_vector(value: Any, name: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{name} must contain three numbers")
    result = [float(v) for v in value]
    if not all(math.isfinite(v) for v in result):
        raise ValueError(f"{name} must be finite")
    return result


def _finite_unit_quaternion(value: Any, name: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 4 or any(isinstance(v, bool) for v in value):
        raise ValueError(f"{name} must contain four finite numbers in wxyz order")
    try:
        result = [float(v) for v in value]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain four finite numbers in wxyz order") from exc
    if not all(math.isfinite(v) for v in result):
        raise ValueError(f"{name} must be finite")
    if abs(math.sqrt(sum(v * v for v in result)) - 1.0) > 1e-6:
        raise ValueError(f"{name} must be a unit quaternion (norm tolerance 1e-6); it is not normalized automatically")
    return result


def sensor_config(config: dict | None = None) -> dict:
    """Validate the small, explicit sensor model before allocating cameras."""
    supplied = config or {}
    result = copy.deepcopy(DEFAULT_CONFIG)
    result.update(supplied)
    if not isinstance(result["lidar_profile"], str) or result["lidar_profile"] not in ("research_floor_rays", "mid360_fov_ideal"):
        raise ValueError("lidar_profile must be research_floor_rays or mid360_fov_ideal")
    if result["lidar_profile"] == "mid360_fov_ideal":
        # Profile defaults apply only to omitted fields. Explicit old research
        # elevations / too-small ranges are errors, never silently clipped.
        if "elevation_degrees" not in supplied:
            result["elevation_degrees"] = list(MID360_IDEAL_ELEVATIONS)
        if "min_range" not in supplied:
            result["min_range"] = 0.1
    for name in ("width", "height", "azimuth_samples", "render_passes"):
        if isinstance(result[name], bool) or not isinstance(result[name], int) or result[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if result["azimuth_samples"] < 8 or result["azimuth_samples"] > 720:
        raise ValueError("azimuth_samples must be between 8 and 720")
    if not isinstance(result["rgb"], bool):
        raise ValueError("rgb must be a boolean")
    if not isinstance(result["temporal_azimuth_phase"], bool):
        raise ValueError("temporal_azimuth_phase must be a boolean")
    for name in ("min_range", "max_range", "horizontal_fov_degrees", "camera_pitch_degrees"):
        result[name] = float(result[name])
        if not math.isfinite(result[name]):
            raise ValueError(f"{name} must be finite")
    if not 0 < result["min_range"] < result["max_range"]:
        raise ValueError("Sensor range requires 0 < min_range < max_range")
    if not 5.0 < result["horizontal_fov_degrees"] < 170.0:
        raise ValueError("horizontal_fov_degrees must be between 5 and 170 degrees")
    for name in ("lidar_offset", "camera_offset"):
        result[name] = _finite_vector(result[name], name)
    result["lidar_mount_quaternion_wxyz"] = _finite_unit_quaternion(
        result["lidar_mount_quaternion_wxyz"], "lidar_mount_quaternion_wxyz")
    elevations = result["elevation_degrees"]
    if not isinstance(elevations, (list, tuple)) or not elevations or len(elevations) > 32:
        raise ValueError("elevation_degrees must have 1 to 32 values")
    result["elevation_degrees"] = [float(v) for v in elevations]
    if not all(math.isfinite(v) and -89.0 <= v <= 89.0 for v in result["elevation_degrees"]):
        raise ValueError("elevation_degrees values must be finite and within [-89, 89]")
    if result["lidar_profile"] == "mid360_fov_ideal":
        if not all(-7.0 <= v <= 52.0 for v in result["elevation_degrees"]):
            raise ValueError("mid360_fov_ideal requires native elevation_degrees within [-7, 52]")
        if result["min_range"] < 0.1:
            raise ValueError("mid360_fov_ideal requires min_range >= 0.1 metres")
    return result


def temporal_azimuth_fraction(acquisition_index: int) -> float:
    """Base-two van der Corput phase: deterministic 0, .5, .25, .75, ...

    This only varies the acquisition's sparse ray sampling within one azimuth
    beam interval. It is not a calibrated physical LiDAR scan timing model.
    """
    if isinstance(acquisition_index, bool) or not isinstance(acquisition_index, int) or acquisition_index < 0:
        raise ValueError("acquisition_index must be a nonnegative integer")
    phase, weight = 0., .5
    while acquisition_index:
        phase += (acquisition_index & 1) * weight
        acquisition_index >>= 1
        weight *= .5
    return phase


def local_ray_directions(config: dict, *, azimuth_phase_rad: float = 0.) -> list[tuple[float, float, float]]:
    """Unit directions in the native lidar frame, before its body mount rotation.

    Identity mounting preserves the original body-frame research rays. Both
    profiles use sparse ideal bands, not a MID360 non-repetitive scan pattern.
    """
    directions = []
    count = config["azimuth_samples"]
    for elevation_degrees in config["elevation_degrees"]:
        elevation = math.radians(elevation_degrees)
        horizontal = math.cos(elevation)
        for index in range(count):
            azimuth = 2.0 * math.pi * index / count + azimuth_phase_rad
            directions.append((horizontal * math.cos(azimuth), horizontal * math.sin(azimuth), math.sin(elevation)))
    return directions


def logical_sensor_states(states: dict, mode: str) -> dict[str, dict]:
    """Maintain A/B sensor identities while their carriers merge or separate.

    Physical activation, not the mode string alone, decides which feedback is
    valid during a transition.  Assembled half poses use the same URDF fixed
    transforms as the model's split activation; no station coordinates enter.
    """
    if states.get("AB", {}).get("active", False):
        result = load_docking_geometry().split_poses_from_combined(states["AB"])
        for value in result.values():
            value["carrier"] = "AB"
        return result
    result = {}
    for actor in ("A", "B"):
        if states.get(actor, {}).get("active", False):
            result[actor] = {**copy.deepcopy(states[actor]), "carrier": actor}
    if not result:
        raise RuntimeError(f"No active sensor carrier in mode {mode}")
    return result


def _own_path(path: str, own_root: str) -> bool:
    """Match USD ancestry, not a prefix that would also hide nearby robots."""
    return bool(path) and (path == own_root or path.startswith(own_root + "/"))


def nearest_external_hit(hits: list[dict], own_root: str, minimum: float, maximum: float,
                         *, occluder_roots=()) -> dict | None:
    """Select the nearest return; self-occluded rays remain unknown.

    Used by both the PhysX callback and pure regression tests.  Hit path strings
    remain private to this function and never become observation semantics.
    """
    nearest = None
    for hit in hits:
        distance = float(hit["distance"])
        if not math.isfinite(distance) or distance < 0.0 or distance > maximum:
            continue
        position = hit["position"]
        if len(position) != 3 or not all(math.isfinite(float(v)) for v in position):
            continue
        if nearest is None or distance < nearest["distance"]:
            roots = (own_root, *occluder_roots)
            nearest = {"distance": distance, "position": [float(v) for v in position],
                       "self": any(_own_path(str(hit.get("collision", "")), root)
                                   or _own_path(str(hit.get("rigid_body", "")), root) for root in roots)}
    # A non-self obstacle inside the clipping distance still occludes farther
    # geometry. Preserve that ray as unknown instead of seeing through it.
    if nearest is None or nearest["distance"] < minimum or nearest.pop("self"):
        return None
    return nearest


class OnboardSensors:
    """Two ego sensors with collision occlusion and optional rendered RGB-D."""

    def __init__(self, sim: Any, scene: dict, output_dir: str | Path, config: dict | None = None) -> None:
        from omni.physx import get_physx_scene_query_interface

        self.sim = sim
        if not bool(getattr(sim.cfg, "enable_scene_query_support", False)):
            raise ValueError("Onboard range sensors require SimulationCfg(enable_scene_query_support=True)")
        self.config = sensor_config(config)
        # Only robot root paths are used, solely to remove self-collisions.
        self.prim_paths = dict(scene["prim_paths"])
        if set(self.prim_paths) != {"A", "B", "AB"}:
            raise ValueError("scene prim_paths must contain A, B, AB")
        self.output_dir = Path(output_dir).resolve() / "sensors"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.query = get_physx_scene_query_interface()
        self.directions = local_ray_directions(self.config)
        self.requires_render = self.config["rgb"]
        self.cameras: dict[str, Any] = {}
        self._sequence = 0
        self._last_timestamp: float | None = None
        self._manifest = (self.output_dir / "manifest.jsonl").open("w", encoding="utf-8")
        self.stats = {"captures": 0, "frames": 0, "rays": 0, "returns": 0, "no_returns": 0,
                      "rgb_frames": 0, "sensor_model": "ideal_physx_ranges_and_pinhole_rgbd",
                      "lidar_profile": self.config["lidar_profile"],
                      "pose_source": "measured_isaac_root_link_ideal_localization",
                      "azimuth_sampling": "temporal_van_der_corput_within_one_beam" if self.config["temporal_azimuth_phase"] else "fixed",
                      "azimuth_beam_interval_rad": 2.*math.pi/self.config["azimuth_samples"]}
        if self.requires_render:
            self._create_cameras()
        calibration = {
            "schema_version": 1, "frame": "map", "length_unit": "metre",
            "model": self.stats["sensor_model"], "config": self.config,
            "body_frame_axes": "+X forward, +Y left, +Z up",
            "quaternion_order": "wxyz", "camera_pose_convention": "world (+X optical forward, +Z up)",
            "lidar_mount": {
                "profile": self.config["lidar_profile"],
                "native_frame_axes": "+X forward, +Y left, +Z up; elevation above native XY plane",
                "translation_body_m": self.config["lidar_offset"],
                "quaternion_body_from_lidar_wxyz": self.config["lidar_mount_quaternion_wxyz"],
                "composition": "q_map_lidar = q_map_body * q_body_lidar; origin = body_position + R_map_body * translation_body_m",
                "source": self.config.get("lidar_mount_source", "simulation_configuration_not_hardware_calibration"),
                "horizontal_fov_degrees": 360.0,
                "native_fov_elevation_degrees": [-7.0, 52.0] if self.config["lidar_profile"] == "mid360_fov_ideal" else None,
                "sampled_elevation_degrees": self.config["elevation_degrees"],
                "scope": "ideal_sparse_FOV_rays_only; no_physical_sensor_mast_or_hardware_scan_calibration",
            },
            "depth_convention": "distance_to_image_plane in metres; invalid/out-of-range is NaN",
            "pose_source": self.stats["pose_source"],
            "self_filter": "rays occluded by current physical carrier are unknown; partner remains an occluding object",
            "combined_half_offsets": load_docking_geometry().combined_offsets,
            "azimuth_sampling": {"mode": self.stats["azimuth_sampling"],
                "beam_interval_rad": self.stats["azimuth_beam_interval_rad"],
                "phase_range_beam_intervals": [0., 1.], "phase_upper_bound_exclusive": True,
                "sequence": "base_two_van_der_corput_starting_zero" if self.config["temporal_azimuth_phase"] else "constant_zero",
                "returns": "new_current_PhysX_first_hit_queries_each_acquisition; no_interpolated_or_reused_hits",
                "scope": "ideal_sparse_collision_ray_sampling_not_MID360_scan_timing"},
            "limitations": ["ideal ranges, no noise or material reflectance", "360 degree sparse body-mounted ray pattern, not MID360 scan timing",
                            "pinhole RGB-D, not RealSense device calibration", "ground truth body pose used only as ideal localization"],
        }
        (self.output_dir / "calibration.json").write_text(json.dumps(calibration, indent=2), encoding="utf-8")

    def _create_cameras(self) -> None:
        import isaaclab.sim as sim_utils
        from isaaclab.sensors import Camera, CameraCfg

        focal = 18.0
        aperture = 2.0 * focal * math.tan(math.radians(self.config["horizontal_fov_degrees"]) / 2)
        for actor in ("A", "B"):
            self.cameras[actor] = Camera(CameraCfg(
                prim_path=f"/World/OnboardSensors/{actor}/Camera",
                width=self.config["width"], height=self.config["height"], update_period=0.0,
                data_types=["rgb", "distance_to_image_plane"], update_latest_camera_pose=True,
                spawn=sim_utils.PinholeCameraCfg(focal_length=focal, horizontal_aperture=aperture,
                                               clipping_range=(self.config["min_range"], self.config["max_range"])),
            ))

    def _cast(self, origin: tuple, direction: tuple, own_root: str) -> dict:
        from pxr import Gf

        hits = []

        def report(hit):
            hits.append({"collision": hit.collision, "rigid_body": hit.rigid_body,
                         "distance": hit.distance, "position": list(hit.position)})
            return True  # PhysX does not guarantee distance order; collect all.

        self.query.raycast_all(Gf.Vec3f(*origin), Gf.Vec3f(*direction), self.config["max_range"], report)
        # Fleet geometry belongs to robot telemetry, not the static map. Keep
        # the NEAREST fleet hit occluding (unknown), including query-cache
        # remnants during activation; never see through it to a farther wall.
        hit = nearest_external_hit(hits, own_root, self.config["min_range"], self.config["max_range"],
                                   occluder_roots=tuple(self.prim_paths.values()))
        return {
            "origin": list(origin), "direction": list(direction),
            "endpoint": hit["position"] if hit else None,
            "hit": hit is not None,
            "distance": hit["distance"] if hit else self.config["max_range"],
        }

    def capture(self, states: dict, mode: str, epoch: int, timestamp: float) -> list[dict]:
        """Capture current rays and images without mutating physics or belief."""
        if not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError("Capture time must be finite and nonnegative")
        if self._last_timestamp is not None and timestamp < self._last_timestamp:
            raise ValueError("Sensor timestamps must not move backwards")
        if self._manifest.closed:
            raise RuntimeError("Sensors have been closed")
        carriers = logical_sensor_states(states, mode)
        self._sequence += 1
        phase_fraction = temporal_azimuth_fraction(self._sequence-1) if self.config["temporal_azimuth_phase"] else 0.
        phase_rad = phase_fraction*self.stats["azimuth_beam_interval_rad"]
        local_directions = local_ray_directions(self.config, azimuth_phase_rad=phase_rad) if self.config["temporal_azimuth_phase"] else self.directions
        results = []
        camera_poses = {}
        for actor, state in carriers.items():
            position, q = _state_pose(state)
            offset = _rotate(q, self.config["lidar_offset"])
            origin = tuple(p + o for p, o in zip(position, offset))
            lidar_q = _mul(q, self.config["lidar_mount_quaternion_wxyz"])
            directions = [_rotate(lidar_q, direction) for direction in local_directions]
            identifier = f"sensor-{actor}-{self._sequence:06d}"
            rays = [self._cast(origin, direction, self.prim_paths[state["carrier"]]) for direction in directions]
            camera_offset = _rotate(q, self.config["camera_offset"])
            camera_position = tuple(p + o for p, o in zip(position, camera_offset))
            pitch = math.radians(self.config["camera_pitch_degrees"])
            # Right-hand rotation around +Y pitches the +X optical axis down.
            camera_q = _mul(q, (math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0))
            camera_poses[actor] = (camera_position, camera_q)
            results.append({
                "id": identifier, "actor": actor, "time": float(timestamp), "epoch": int(epoch),
                "frame": "map", "mode": mode, "carrier": state["carrier"],
                "origin": list(origin), "pose": list(state["pose"]), "quaternion_wxyz": list(q),
                "lidar_profile": self.config["lidar_profile"],
                "lidar_pose": {"position": list(origin), "quaternion_wxyz": list(lidar_q), "convention": "world"},
                "rays": rays, "image_path": None, "depth_path": None,
                "sensor_model": self.stats["sensor_model"], "max_range": self.config["max_range"],
                "azimuth_sampling": self.stats["azimuth_sampling"],
                "azimuth_phase_fraction": phase_fraction, "azimuth_phase_rad": phase_rad,
                "pose_source": self.stats["pose_source"],
                "camera_pose": {"position": list(camera_position), "quaternion_wxyz": list(camera_q), "convention": "world"},
            })
        if self.requires_render:
            self._capture_images(results, camera_poses, timestamp)
        for frame in results:
            destination = self.output_dir / f"{frame['id']}.json"
            frame["ranges_path"] = str(destination)
            destination.write_text(json.dumps(frame, separators=(",", ":"), allow_nan=False), encoding="utf-8")
            compact = {key: value for key, value in frame.items() if key != "rays"}
            compact["ray_count"] = len(frame["rays"])
            compact["return_count"] = sum(ray["hit"] for ray in frame["rays"])
            self._manifest.write(json.dumps(compact, separators=(",", ":"), allow_nan=False) + "\n")
            self.stats["rays"] += compact["ray_count"]
            self.stats["returns"] += compact["return_count"]
            self.stats["no_returns"] += compact["ray_count"] - compact["return_count"]
        self._manifest.flush()
        self.stats["captures"] += 1
        self.stats["frames"] += len(results)
        self._last_timestamp = timestamp
        return results

    def _capture_images(self, frames: list[dict], camera_poses: dict, timestamp: float) -> None:
        import numpy as np
        from PIL import Image
        import torch

        dt = 0.0 if self._last_timestamp is None else timestamp - self._last_timestamp
        with torch.inference_mode():
            for actor, (position, q) in camera_poses.items():
                camera = self.cameras[actor]
                camera.set_world_poses(
                    torch.tensor([position], dtype=torch.float32, device=camera.device),
                    torch.tensor([q], dtype=torch.float32, device=camera.device), convention="world",
                )
            # sim.render() refreshes Fabric transforms and render products only;
            # sim.step(render=True) would advance physics and is forbidden here.
            for _ in range(self.config["render_passes"]):
                self.sim.render()
            for frame in frames:
                camera = self.cameras[frame["actor"]]
                camera.update(dt, force_recompute=True)
                rgb = camera.data.output["rgb"][0].detach().cpu().numpy()[..., :3].copy()
                depth = camera.data.output["distance_to_image_plane"][0].detach().cpu().numpy().copy().squeeze(-1)
                if rgb.shape != (self.config["height"], self.config["width"], 3):
                    raise RuntimeError("Onboard renderer produced an unexpected RGB shape")
                if depth.shape != (self.config["height"], self.config["width"]):
                    raise RuntimeError("Onboard renderer produced an unexpected depth shape")
                invalid = ~np.isfinite(depth) | (depth <= self.config["min_range"]) | (depth > self.config["max_range"])
                depth[invalid] = np.nan
                image_path = self.output_dir / f"{frame['id']}.png"
                depth_path = self.output_dir / f"{frame['id']}-depth.npy"
                Image.fromarray(rgb.astype(np.uint8)).save(image_path)
                np.save(depth_path, depth.astype(np.float32), allow_pickle=False)
                frame["image_path"] = str(image_path)
                frame["depth_path"] = str(depth_path)
                renderer_k = camera.data.intrinsic_matrices[0].detach().cpu().tolist()
                frame["camera_intrinsics_raw_renderer"] = renderer_k
                frame["camera_intrinsics"] = rtx_intrinsics_for_integer_pixels(renderer_k)
                frame["camera_pixel_convention"] = "integer_centres; RTX raster principal point shifted by (-0.5,-0.5) pixels"
                frame["depth_valid_fraction"] = float((~invalid).mean())
                self.stats["rgb_frames"] += 1

    def close(self) -> None:
        """Close owned files; Isaac owns camera/render-product lifecycle."""
        if not self._manifest.closed:
            self._manifest.flush()
            self._manifest.close()

