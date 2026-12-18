"""Measured RGB-D geometry for the evidence-scoped mission runtime.

This module consumes only a depth image, calibration, timestamped camera pose,
and optional measured robot envelopes. It never reads scene obstacle definitions
or ground-truth object labels. ``distance_to_image_plane`` is optical-axis depth,
not Euclidean range. No-return, clipped, masked, and occluded space stay unknown.

Heights are relative to an explicitly configured map-frame ground-z prior. The
output describes visible samples and locally fitted surfaces; it does not certify
whole ground support, stair height, traversability, or a load-bearing material.
Only NumPy is needed; importing this module does not initialize Isaac.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from .support_surfaces import SupportSurfaceMap


DEFAULT_CONFIG = {
    "resolution": 0.15,
    "ground_z": 0.0,
    "support_surfaces": [],
    "ground_tolerance": 0.08,
    "obstacle_height": 0.12,
    "navigation_clearance_height_m": None,
    "min_depth": 0.035,
    "max_depth": None,
    "max_points": 4096,
    "sample_stride": 1,
    "include_points": False,
    "min_patch_points": 6,
    "max_patch_slope_degrees": 15.0,
    "max_patch_residual": 0.02,
}


def _config(config: dict | None) -> dict:
    result = dict(DEFAULT_CONFIG)
    supplied = dict(config or {})
    for alias, name in (("grid_resolution", "resolution"), ("obstacle_min_height", "obstacle_height")):
        if alias in supplied and name not in supplied:
            supplied[name] = supplied[alias]
    result.update({key: supplied[key] for key in DEFAULT_CONFIG if key in supplied})
    for name in ("resolution", "ground_tolerance", "obstacle_height", "min_depth", "max_patch_residual"):
        value = result[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Depth geometry {name} must be finite and positive")
    for name in ("ground_z", "max_patch_slope_degrees"):
        value = result[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"Depth geometry {name} must be finite")
    if not 0 <= result["max_patch_slope_degrees"] < 90:
        raise ValueError("Patch slope threshold must be in [0, 90)")
    for name in ("max_points", "sample_stride", "min_patch_points"):
        value = result[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"Depth geometry {name} must be a positive integer")
    if result["min_patch_points"] < 3:
        raise ValueError("A surface fit requires at least three points")
    if not isinstance(result["include_points"], bool):
        raise ValueError("include_points must be a boolean")
    if result["obstacle_height"] < result["ground_tolerance"]:
        raise ValueError("Obstacle threshold must not overlap the ground-height band")
    clearance = result["navigation_clearance_height_m"]
    if clearance is not None and (isinstance(clearance, bool) or not isinstance(clearance, (int, float))
            or not math.isfinite(clearance) or clearance <= max(result["obstacle_height"], result["ground_tolerance"])):
        raise ValueError("navigation_clearance_height_m must be finite and exceed the ground and obstacle thresholds")
    maximum = result["max_depth"]
    if maximum is not None and (isinstance(maximum, bool) or not isinstance(maximum, (int, float))
                                or not math.isfinite(maximum) or maximum <= result["min_depth"]):
        raise ValueError("max_depth must be finite and exceed min_depth")
    support = SupportSurfaceMap(result["support_surfaces"], result["ground_z"])
    result["support_surfaces"] = support.surfaces
    result["_support_map"] = support
    return result


def _pose_transform(camera_pose: dict) -> tuple[np.ndarray, np.ndarray, str]:
    if not isinstance(camera_pose, dict):
        raise ValueError("Camera pose is missing")
    convention = camera_pose.get("convention")
    if convention not in ("world", "ros", "opengl"):
        raise ValueError("An explicit world, ros, or opengl camera convention is required")
    position = np.asarray(camera_pose.get("position"), dtype=np.float64)
    quaternion = np.asarray(camera_pose.get("quaternion_wxyz"), dtype=np.float64)
    if position.shape != (3,) or quaternion.shape != (4,) or not np.isfinite(position).all() or not np.isfinite(quaternion).all():
        raise ValueError("Camera pose needs finite position[3] and quaternion_wxyz[4]")
    norm = np.linalg.norm(quaternion)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("Camera quaternion has invalid norm")
    w, x, y, z = quaternion / norm
    rotation = np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y)],
        [2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x)],
        [2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)],
    ])
    return position, rotation, convention


def backproject_pixels(pixels_uv: Any, depths_m: Any, intrinsics: Any, camera_pose: dict) -> np.ndarray:
    """Project selected valid pixels to map XYZ using optical-axis depth.

    ``pixels_uv`` is an N x 2 array of (column, row), ``depths_m`` is length N,
    and ``intrinsics`` is the recorded 3 x 3 pinhole K matrix. Pixel coordinates
    use the same integer-center convention as K; no half-pixel shift is added.

    Isaac ``world`` camera axes are +X forward, +Y left, +Z up. ROS axes are
    +X right, +Y down, +Z forward; OpenGL axes are +X right, +Y up, -Z forward.
    The supplied quaternion must describe that explicitly named camera frame.
    Invalid pixels/depths are rejected, never converted to distant points.
    """
    pixels = np.asarray(pixels_uv, dtype=np.float64)
    depths = np.asarray(depths_m, dtype=np.float64)
    matrix = np.asarray(intrinsics, dtype=np.float64)
    if pixels.ndim != 2 or pixels.shape[1] != 2 or depths.shape != (len(pixels),):
        raise ValueError("Selected pixels need Nx2 coordinates and N depths")
    if not np.isfinite(pixels).all() or not np.isfinite(depths).all() or np.any(depths <= 0):
        raise ValueError("Selected pixel coordinates/depths must be finite, with positive depth")
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or matrix[0, 0] <= 0 or matrix[1, 1] <= 0:
        raise ValueError("Camera intrinsics require finite 3x3 K and positive focal lengths")
    if not np.allclose(matrix[2], [0, 0, 1], atol=1e-9):
        raise ValueError("Camera intrinsics must use the standard pinhole last row")
    try:
        inverse = np.linalg.inv(matrix)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Camera intrinsics are singular") from exc
    position, rotation, convention = _pose_transform(camera_pose)
    optical = np.column_stack((pixels, np.ones(len(pixels)))) @ inverse.T
    optical *= depths[:, None]
    if convention == "world":
        local = np.column_stack((optical[:, 2], -optical[:, 0], -optical[:, 1]))
    elif convention == "opengl":
        local = optical * np.array([1.0, -1.0, -1.0])
    else:
        local = optical
    points = local @ rotation.T + position
    if not np.isfinite(points).all():
        raise ValueError("Calibration produced non-finite map coordinates")
    return points


def _exclude(points: np.ndarray, boxes: list[dict] | None) -> np.ndarray:
    """Mask tracked robot envelopes without exposing geometry behind them."""
    keep = np.ones(len(points), dtype=bool)
    for box in boxes or []:
        center = np.asarray(box.get("center"), dtype=np.float64)
        extents = np.asarray(box.get("half_extents"), dtype=np.float64)
        yaw = float(box.get("yaw", 0.0))
        if (center.shape != (3,) or extents.shape != (3,) or not np.isfinite(center).all()
                or not np.isfinite(extents).all() or np.any(extents <= 0) or not math.isfinite(yaw)):
            raise ValueError("Excluded boxes require finite center[3], positive half_extents[3], and yaw")
        delta = points - center
        c, s = math.cos(yaw), math.sin(yaw)
        local_x = c * delta[:, 0] + s * delta[:, 1]
        local_y = -s * delta[:, 0] + c * delta[:, 1]
        inside = ((np.abs(local_x) <= extents[0]) & (np.abs(local_y) <= extents[1])
                  & (np.abs(delta[:, 2]) <= extents[2]))
        keep &= ~inside
    return keep


def _surface_patch(points: np.ndarray, config: dict) -> dict | None:
    """Fit only a locally observed, non-collinear, nearly horizontal patch."""
    if len(points) < config["min_patch_points"]:
        return None
    xy = points[:, :2] - points[:, :2].mean(axis=0)
    if np.linalg.matrix_rank(xy, tol=1e-6) < 2:
        return None
    design = np.column_stack((xy, np.ones(len(points))))
    coefficients, _, _, _ = np.linalg.lstsq(design, points[:, 2], rcond=None)
    residual = np.abs(points[:, 2] - design @ coefficients)
    residual_p95 = float(np.quantile(residual, .95))
    slope = math.degrees(math.atan(math.hypot(*coefficients[:2])))
    if slope > config["max_patch_slope_degrees"] or residual_p95 > config["max_patch_residual"]:
        return None
    return {
        "height_above_reference_m": float(np.median([p[2] - config["_support_map"].height_at(p) for p in points])),
        "slope_degrees": float(slope), "fit_residual_p95_m": residual_p95,
        "sample_count": len(points),
        "meaning": "visible local surface patch; complete support extent and load-bearing strength are unknown",
    }


def _empty(frame: dict, config: dict) -> dict:
    timestamp = frame.get("time")
    timestamp = float(timestamp) if not isinstance(timestamp, bool) and isinstance(timestamp, (int, float)) and math.isfinite(timestamp) else None
    epoch = frame.get("epoch")
    epoch = epoch if isinstance(epoch, int) and not isinstance(epoch, bool) and epoch >= 0 else None
    result = {
        "schema_version": 1, "status": "unknown", "reason": "DEPTH_UNAVAILABLE",
        "evidence_id": frame.get("id") if isinstance(frame.get("id"), str) else None,
        "actor": frame.get("actor") if isinstance(frame.get("actor"), str) else None,
        "carrier": frame.get("carrier") if isinstance(frame.get("carrier"), str) else None,
        "time": timestamp, "epoch": epoch, "frame": "map",
        "source": "recorded_onboard_optical_depth", "cells": [],
        "measurements": {"observed_height_range_m": None, "max_observed_height_m": None,
                         "visible_bounds_map_m": None, "observed_ground_cell_count": 0,
                         "observed_obstacle_cell_count": 0, "horizontal_patch_count": 0,
                         "observed_overhead_cell_count": 0,
                         "ground_support": "unknown", "complete_surface_extent": "unknown"},
        "counts": {"total_pixels": 0, "valid_depth_pixels": 0, "invalid_or_out_of_range_pixels": 0,
                   "masked_pixels": 0, "sampled_valid_points": 0, "excluded_points": 0,
                   "retained_points": 0, "valid_depth_fraction": 0.0, "overhead_points": 0},
        "assumptions": {"ground_z": config["ground_z"], "ground_reference": "configured_map_z_prior_not_estimated",
                        "ground_tolerance": config["ground_tolerance"], "obstacle_height": config["obstacle_height"],
                        "resolution": config["resolution"], "no_return": "unknown",
                        "navigation_clearance_height_m": config["navigation_clearance_height_m"],
                        "navigation_clearance_scope": "declared local-support-relative envelope for current unloaded D1h/D1 and existing sensor mounts; no added payload or manipulator; None preserves all-height occupancy",
                        "overhead_returns": "visible geometry retained; above the configured support-relative body envelope is unknown for navigation, never free",
                        "depth_type": "distance_to_image_plane"},
        "limitations": ["Only sampled visible depth returns are measured; no free-space ray projection is applied",
                        "Missing or masked returns do not establish ground, a gap, or a traversable route",
                        "Observed maximum height is not a complete obstacle or stair-height measurement",
                        "No semantic class, whole-footprint support, or skill capability is certified"],
    }
    if config["support_surfaces"]:
        result["assumptions"]["ground_reference"] = "surveyed_support_height_at_each_measured_xy"
        result["assumptions"]["support_prior"] = config["_support_map"].public_prior()
    if config["include_points"]:
        result["world_points"] = []
        result["pixel_samples"] = []
    return result


def analyze_depth_frame(frame: dict, depth: Any = None, config: dict | None = None, *,
                        exclude_boxes: list[dict] | None = None, valid_mask: Any = None) -> dict:
    """Produce bounded JSON-safe geometry from a sensor frame and its RGB-D.

    ``depth`` may be supplied directly; otherwise the frame's trusted internal
    ``depth_path`` is loaded with ``allow_pickle=False``. Invalid/missing sensor
    data returns an explicit unknown result. Invalid configuration raises.

    ``exclude_boxes`` are measured robot envelopes, each with map-frame
    ``center=[x,y,z]``, ``half_extents=[hx,hy,hz]`` and ``yaw`` in radians. They
    remove endpoints before summaries and cell integration; they never reveal
    surfaces behind the robot. ``valid_mask`` is an optional image-sized boolean
    sensor mask. ``world_points`` and matching ``pixel_samples`` are included only
    when config.include_points is true and never exceed config.max_points.
    """
    config = _config(config)
    result = _empty(frame, config)
    if depth is None:
        path = frame.get("depth_path")
        if not isinstance(path, str) or not path:
            return result
        try:
            depth = np.load(Path(path), allow_pickle=False)
        except (OSError, ValueError, TypeError):
            result["reason"] = "DEPTH_FILE_UNAVAILABLE_OR_INVALID"
            return result
    try:
        depth = np.asarray(depth)
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        if depth.ndim != 2 or not depth.size or depth.dtype.kind not in "fiu":
            raise ValueError("Depth image must be a nonempty numeric HxW image")
        depth = depth.astype(np.float64, copy=False)
    except (ValueError, TypeError):
        result["reason"] = "INVALID_DEPTH_IMAGE"
        return result
    maximum = config["max_depth"] if config["max_depth"] is not None else frame.get("max_range")
    if isinstance(maximum, bool) or not isinstance(maximum, (int, float)) or not math.isfinite(maximum) or maximum <= config["min_depth"]:
        result["reason"] = "INVALID_OR_MISSING_DEPTH_RANGE"
        return result
    valid = np.isfinite(depth) & (depth > config["min_depth"]) & (depth <= maximum)
    counts = result["counts"]
    counts.update(total_pixels=int(depth.size), valid_depth_pixels=int(valid.sum()),
                  invalid_or_out_of_range_pixels=int((~valid).sum()), valid_depth_fraction=float(valid.mean()))
    if valid_mask is not None:
        mask = np.asarray(valid_mask)
        if mask.shape != depth.shape or mask.dtype.kind != "b":
            raise ValueError("Depth valid_mask must be an image-sized boolean array")
        counts["masked_pixels"] = int((valid & ~mask).sum())
        valid &= mask
    height, width = depth.shape
    stride = max(config["sample_stride"], math.ceil(math.sqrt(depth.size / config["max_points"])))
    while math.ceil(height / stride) * math.ceil(width / stride) > config["max_points"]:
        stride += 1
    rows, columns = np.meshgrid(np.arange(0, height, stride), np.arange(0, width, stride), indexing="ij")
    selected = valid[rows, columns]
    pixels = np.column_stack((columns[selected], rows[selected]))
    depths = depth[rows[selected], columns[selected]]
    result["sampling"] = {"pixel_stride": stride, "max_points": config["max_points"],
                          "image_width": width, "image_height": height}
    counts["sampled_valid_points"] = len(pixels)
    try:
        points = backproject_pixels(pixels, depths, frame.get("camera_intrinsics"), frame.get("camera_pose"))
    except (ValueError, TypeError, np.linalg.LinAlgError):
        result["reason"] = "INVALID_OR_MISSING_CAMERA_CALIBRATION"
        return result
    keep = _exclude(points, exclude_boxes)
    counts["excluded_points"] = int((~keep).sum())
    points, pixels = points[keep], pixels[keep]
    counts["retained_points"] = len(points)
    if not len(points):
        result["reason"] = "NO_RETAINED_VISIBLE_DEPTH"
        return result
    references = np.array([config["_support_map"].height_at(point) for point in points])
    heights = points[:, 2] - references
    # Vertical support queries are discontinuous at a riser. Only calibrated
    # points on the surveyed vertical face (10 um numerical tolerance) stay
    # unknown; they do not free cells or certify skill traversability.
    riser = np.array([config["_support_map"].matching_stair_riser(point.tolist()) is not None
                      for point in points], dtype=bool)
    ground = (np.abs(heights) <= config["ground_tolerance"]) & ~riser
    clearance = config["navigation_clearance_height_m"]
    overhead = ((heights > clearance) & ~riser) if clearance is not None else np.zeros(len(points), dtype=bool)
    obstacle = (heights > config["obstacle_height"]) & ~riser & ~overhead
    below = (heights < -config["ground_tolerance"]) & ~riser
    counts["surveyed_riser_points"] = int(riser.sum())
    counts["overhead_points"] = int(overhead.sum())
    result["assumptions"]["surveyed_riser_returns"] = {
        "source": "surveyed_test_fixture", "classification": "unknown_not_free_or_novel_obstacle",
        "match_tolerance_m": 1e-5,
        "limitation": "Does not certify stair traversability."}
    groups: dict[tuple[int, int], list[int]] = {}
    for i, point in enumerate(points):
        key = (math.floor(point[0] / config["resolution"]), math.floor(point[1] / config["resolution"]))
        groups.setdefault(key, []).append(i)
    for (ix, iy), selected_points in sorted(groups.items()):
        group = points[selected_points]
        g, o, b, h = ground[selected_points], obstacle[selected_points], below[selected_points], overhead[selected_points]
        cell_heights = heights[selected_points]
        cell = {"ix": ix, "iy": iy, "min_z": float(group[:, 2].min()), "max_z": float(group[:, 2].max()),
                "min_height_above_support": float(heights[selected_points].min()),
                "max_height_above_support": float(heights[selected_points].max()),
                "support_height_range_m": [float(references[selected_points].min()), float(references[selected_points].max())],
                "n": len(group), "ground_count": int(g.sum()), "obstacle_count": int(o.sum()),
                "below_ground_count": int(b.sum()), "ambiguous_count": int((~(g | o | b | h)).sum()),
                "overhead_count": int(h.sum()),
                "ground_height_range_m": [float(cell_heights[g].min()), float(cell_heights[g].max())] if g.any() else None,
                "navigation_obstacle_height_range_m": [float(cell_heights[o].min()), float(cell_heights[o].max())] if o.any() else None,
                "surveyed_riser_count": int(riser[selected_points].sum()),
                "horizontal_patch": _surface_patch(group, config)}
        result["cells"].append(cell)
    result["status"] = "measured"
    result["reason"] = "VISIBLE_DEPTH_SAMPLES"
    result["measurements"].update(
        observed_height_range_m=[float(heights.min()), float(heights.max())],
        max_observed_height_m=float(heights.max()),
        visible_bounds_map_m={"min": points.min(axis=0).tolist(), "max": points.max(axis=0).tolist()},
        observed_ground_cell_count=sum(cell["ground_count"] > 0 for cell in result["cells"]),
        observed_obstacle_cell_count=sum(cell["obstacle_count"] > 0 for cell in result["cells"]),
        observed_overhead_cell_count=sum(cell["overhead_count"] > 0 for cell in result["cells"]),
        horizontal_patch_count=sum(cell["horizontal_patch"] is not None for cell in result["cells"]),
        ground_support="observed_samples_only" if ground.any() else "unknown",
    )
    if config["include_points"]:
        result["world_points"] = points.tolist()
        result["pixel_samples"] = pixels.tolist()
    return result
