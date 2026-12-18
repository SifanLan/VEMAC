"""Public action semantics, independent of scene truth and sensor processing."""
from __future__ import annotations

import math

SCAN_YAW_DELTA = math.pi / 3


def scan_target_pose(pose):
    return [*pose[:2], (pose[2]+SCAN_YAW_DELTA+math.pi) % (2*math.pi)-math.pi]


def scan_affordance(actor, robot, epoch, available, views_used=None, *, max_views=6, mode=None):
    """Describe an executable proposal; its target is not a new observation."""
    allowed_mode = mode is None or mode in ("SPLIT", "COMBINED")
    enabled = bool(available and robot.get("active") and not robot.get("busy") and allowed_mode)
    pose = list(robot["pose"])
    return {"enabled": enabled, "command": {"skill": "observe", "actor": actor, "target": "scan", "expected_epoch": epoch},
            "start_pose": pose, "target_pose": scan_target_pose(pose),
            "relative_yaw_delta_rad": SCAN_YAW_DELTA, "views_used": views_used, "max_local_views": max_views,
            "semantics": "Each scan targets +60 degrees from its current measured yaw. Repeated successful scans at the same XY acquire different directions; six successful turns span 360 degrees.",
            "budget_counts": "accepted scan attempts; a failed attempt does not prove a new observed direction",
            "target_is": "predicted_skill_target_not_a_new_measurement",
            "completion": "SCAN_TURN_COMPLETED; sensor evidence is recorded separately"}
