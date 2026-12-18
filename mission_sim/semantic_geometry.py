"""Associate a decoded marker with a measured, registered RGB-D surface point.

This is a marker-surface observation, not a device extent, object center, safe
approach pose, or navigation goal. Identity pixels, depth, K and camera pose
must belong to one sensor record. Color validity is intentionally independent.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np

from .depth_geometry import backproject_pixels


_UNSET = object()
POSITION_MEANING = "Measured visible marker surface center; not the whole device, device center, or a navigation goal."


def load_recorded_depth(frame):
    """Read a trusted sensor-record path once, without pickle deserialization."""
    path = frame.get("depth_path")
    if not isinstance(path, str) or not path:
        return None
    try:
        return np.load(Path(path), allow_pickle=False)
    except (OSError, ValueError, TypeError):
        return None


def _center(corners):
    corners = np.asarray(corners, dtype=np.float64)
    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        raise ValueError("INVALID_MARKER_CORNERS")
    edges = np.roll(corners, -1, axis=0) - corners
    turns = edges[:, 0] * np.roll(edges, -1, axis=0)[:, 1] - edges[:, 1] * np.roll(edges, -1, axis=0)[:, 0]
    if not (np.all(turns > 1e-6) or np.all(turns < -1e-6)):
        raise ValueError("INVALID_MARKER_CORNERS")
    # A planar square's center is the intersection of its diagonals. Averaging
    # projected corners would move the center under a perspective transform.
    homogeneous = np.column_stack((corners, np.ones(4)))
    intersection = np.cross(np.cross(homogeneous[0], homogeneous[2]),
                            np.cross(homogeneous[1], homogeneous[3]))
    if abs(intersection[2]) < 1e-9:
        raise ValueError("INVALID_MARKER_CORNERS")
    return intersection[:2] / intersection[2], corners, edges


def associate_visual_depth(frame, observations, depth=_UNSET, *, rgb_shape=None):
    """Return copied observations with an independently valid position result.

    The current Isaac sensor emits registered RGB and optical depth from one
    pinhole camera. Other adapters must explicitly declare
    ``rgb_depth_registered=True`` and provide the same calibration convention.
    RGB/depth dimensions are checked; no resizing or implicit registration is
    attempted. ``rgb_shape`` may be supplied by a trusted in-memory image
    reader; otherwise only the image-file header is read once per frame.

    A 5x5 interior marker-center patch requires a valid center, >=80% valid
    depths, and total depth spread <=max(3cm, 2% of median depth). These are
    conservative quality gates, not a calibrated position covariance. Missing,
    sparse, discontinuous, or unregistered support remains unknown. A median
    optical depth is backprojected at the subpixel marker center.
    """
    result = copy.deepcopy(observations)
    for row in result:
        row["observed_position_map_m"] = None
        row["position_measurement"] = {
            "status": "unknown", "reason": "IDENTITY_NOT_CONFIRMED", "frame": "map",
            "evidence_id": frame.get("id"), "time": frame.get("time"), "epoch": frame.get("epoch"),
            "actor": frame.get("actor"), "carrier": frame.get("carrier", frame.get("actor")),
            "source": "same_frame_registered_depth_at_decoded_marker",
            "meaning": POSITION_MEANING,
            "limits": "Single visible surface sample with ideal recorded camera pose; depth spread is not position accuracy. No device extent or safe approach is inferred.",
        }
    identified = [row for row in result if row.get("identity_confirmed")]
    if not identified:
        return result

    def unavailable(reason):
        for row in identified:
            row["position_measurement"]["reason"] = reason
        return result

    registered = frame.get("rgb_depth_registered", frame.get("sensor_model") == "ideal_physx_ranges_and_pinhole_rgbd")
    if registered is not True or frame.get("depth_type", "distance_to_image_plane") != "distance_to_image_plane":
        return unavailable("REGISTERED_OPTICAL_DEPTH_REQUIRED")
    if frame.get("frame") != "map":
        return unavailable("MAP_FRAME_CAMERA_POSE_REQUIRED")
    if depth is _UNSET:
        depth = load_recorded_depth(frame)
    try:
        depth = np.asarray(depth)
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        if depth.ndim != 2 or not depth.size or depth.dtype.kind not in "fiu":
            raise ValueError
    except (ValueError, TypeError):
        return unavailable("REGISTERED_DEPTH_UNAVAILABLE")
    if rgb_shape is None:
        try:
            from PIL import Image
            with Image.open(frame["image_path"]) as image:
                rgb_shape = (image.height, image.width)
        except (KeyError, TypeError, ValueError, OSError):
            return unavailable("RGB_DIMENSIONS_UNAVAILABLE")
    if tuple(rgb_shape[:2]) != depth.shape:
        return unavailable("RGB_DEPTH_DIMENSIONS_MISMATCH")
    maximum = frame.get("max_range")
    if (isinstance(maximum, bool) or not isinstance(maximum, (int, float))
            or not math.isfinite(maximum) or maximum <= .035):
        return unavailable("INVALID_DEPTH_RANGE")

    height, width = depth.shape
    for row in identified:
        measurement = row["position_measurement"]
        if (any(row.get(key) != frame.get(frame_key) for key, frame_key in
                (("evidence_id", "id"), ("actor", "actor"), ("time", "time"), ("epoch", "epoch")))
                or row.get("carrier", row.get("actor")) != frame.get("carrier", frame.get("actor"))):
            measurement["reason"] = "VISUAL_DEPTH_RECORD_MISMATCH"
            continue
        try:
            center, corners, edges = _center(row.get("marker_corners_px"))
        except (ValueError, TypeError):
            measurement["reason"] = "INVALID_MARKER_CORNERS"
            continue
        measurement["marker_center_px"] = center.tolist()
        u, v = np.floor(center + .5).astype(int)
        radius = 2
        if u-radius < 0 or v-radius < 0 or u+radius >= width or v+radius >= height:
            measurement["reason"] = "MARKER_CENTER_PATCH_CLIPPED"
            continue
        # Keep the entire small patch strictly inside the decoded marker, away
        # from its border where a foreground/background depth edge is likely.
        delta = center - corners
        edge_distances = np.abs(edges[:, 0] * delta[:, 1] - edges[:, 1] * delta[:, 0]) / np.linalg.norm(edges, axis=1)
        if edge_distances.min() <= math.sqrt(2) * (radius + .5):
            measurement["reason"] = "INSUFFICIENT_MARKER_INTERIOR_SUPPORT"
            continue
        patch = np.asarray(depth[v-radius:v+radius+1, u-radius:u+radius+1], dtype=np.float64)
        valid = np.isfinite(patch) & (patch > .035) & (patch <= maximum)
        measurement.update(patch_radius_px=radius, valid_depth_count=int(valid.sum()),
                           patch_pixel_count=int(patch.size), valid_depth_fraction=float(valid.mean()))
        if not valid[radius, radius]:
            measurement["reason"] = "CENTER_DEPTH_INVALID"
            continue
        if valid.mean() < .8:
            measurement["reason"] = "SPARSE_LOCAL_DEPTH_SUPPORT"
            continue
        values = patch[valid]
        median = float(np.median(values))
        spread = float(values.max() - values.min())
        allowed_spread = max(.03, .02 * median)
        measurement.update(optical_depth_m=median, depth_spread_m=spread, max_allowed_depth_spread_m=allowed_spread)
        if spread > allowed_spread:
            measurement["reason"] = "LOCAL_DEPTH_DISCONTINUITY"
            continue
        try:
            point = backproject_pixels([center], [median], frame.get("camera_intrinsics"), frame.get("camera_pose"))[0]
        except (ValueError, TypeError):
            measurement["reason"] = "INVALID_CAMERA_CALIBRATION"
            continue
        row["observed_position_map_m"] = point.tolist()
        measurement.update(status="measured", reason="REGISTERED_MARKER_SURFACE_MEASURED")
    return result
