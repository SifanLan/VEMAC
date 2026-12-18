"""Measured world-XY hold proposal for the combined legged robot.

This function grants no authority and never changes a pose or map. The runtime
must retain its original scan-site, observed-support and execution guards.
"""
from __future__ import annotations

import math


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _vector(value, length):
    return isinstance(value, (list, tuple)) and len(value) == length and all(_number(v) for v in value)


def _clip(value, limit):
    return max(-limit, min(limit, value))


def ab_stationary_control(*, pose, linear_velocity, yaw_rate, origin_pose, target_yaw,
                          dt, now, epoch, generation, support_clear, previous=None):
    """Return a bounded proposal and the next fixed-site world-velocity PI state.

    A site is its actual fixed XY origin, morphology epoch and authority
    generation. Changing yaw/job within that site does not rotate or reset the
    WORLD-frame neutral estimate. A new site or navigation must clear it. The
    first/repeated/stale sample never integrates. Missing measured velocity is
    rejected, rather than being interpreted as a stopped robot.

    Unknown support or the unchanged 40 mm site guard removes position/yaw
    pursuit. Only measured velocity braking and a bounded neutral remain. This
    is a control proposal, not support permission or a stopping certificate.
    """
    control = {"source": "combined_robot_fixed_site_actual_world_XY_velocity_PI",
        "time": now if _number(now) else None, "valid": False,
        "velocity_feedback_valid": False, "candidate_only": True,
        "execution_authorized": False, "command": [0., 0., 0.],
        "world_bias_correction_mps": [0., 0.], "integration_dt_s": 0.,
        "body_command_limits_mps": [.22, .12], "yaw_command_limit_rad_s": .45,
        "correction_limit_mps": .12, "original_scan_guard_drift_m": .04,
        "reason": "AB_STATIONARY_REQUIRES_FINITE_ACTUAL_ROOT_VELOCITY_AND_SITE"}
    if not (_vector(pose, 3) and _vector(linear_velocity, 3) and _vector(origin_pose, 3)
            and _number(yaw_rate) and _number(target_yaw) and _number(dt) and dt >= 0
            and _number(now) and isinstance(epoch, int) and not isinstance(epoch, bool)
            and isinstance(generation, int) and not isinstance(generation, bool)
            and epoch >= 0 and generation >= 0 and isinstance(support_clear, bool)):
        return control
    scope = ["AB_stationary_site", epoch, generation, list(origin_pose[:2])]
    previous = previous if isinstance(previous, dict) else {}
    last = previous.get("time")
    same_site = (previous.get("valid") is True and previous.get("scope") == scope
                 and _vector(previous.get("world_bias_correction_mps"), 2)
                 and _number(last) and 0 <= now-last <= max(.1, 3.*dt))
    integral = list(previous["world_bias_correction_mps"]) if same_site else [0., 0.]
    integration_dt = min(dt, now-last) if same_site and now > last else 0.
    error = [origin_pose[i]-pose[i] for i in (0, 1)]
    drift = math.hypot(*error)
    position_allowed = support_clear and drift <= .04
    reference = [1.5*v for v in error] if position_allowed else [0., 0.]
    magnitude = math.hypot(*reference)
    if magnitude > .04:
        reference = [.04*v/magnitude for v in reference]
    velocity_error = [reference[i]-linear_velocity[i] for i in (0, 1)]
    proposed = [_clip(integral[i]+3.*integration_dt*velocity_error[i], .12) for i in (0, 1)]
    c, s = math.cos(pose[2]), math.sin(pose[2])

    def proposal(correction):
        world = [reference[i]+.65*velocity_error[i]+correction[i] for i in (0, 1)]
        body = [c*world[0]+s*world[1], -s*world[0]+c*world[1]]
        bounded = [_clip(body[0], .22), _clip(body[1], .12)]
        return world, body, bounded

    world, unbounded_body, bounded_body = proposal(proposed)
    # The final actuator limits live in the rotating body frame. Check the
    # actual saturated residual against the proposed world-I change there.
    step = [proposed[i]-integral[i] for i in (0, 1)]
    body_step = [c*step[0]+s*step[1], -s*step[0]+c*step[1]]
    antiwindup = any((unbounded_body[i]-bounded_body[i])*body_step[i] > 1e-15 for i in (0, 1))
    if antiwindup:
        proposed = integral
        world, unbounded_body, bounded_body = proposal(proposed)
    radial_speed = -sum(error[i]*linear_velocity[i] for i in (0, 1))/drift if drift > 1e-9 else 0.
    predicted = drift+.15*max(0., radial_speed)
    yaw_scale = max(0., min(1., (.03-predicted)/.02)) if position_allowed else 0.
    yaw_error = math.atan2(math.sin(target_yaw-pose[2]), math.cos(target_yaw-pose[2]))
    if abs(yaw_error) < .02:
        yaw_error = 0.
    yaw = _clip(yaw_scale*1.2*yaw_error-.25*yaw_rate, .45)
    control.update(valid=True, velocity_feedback_valid=True, scope=scope,
        reason="BOUNDED_AB_FIXED_SITE_WORLD_XY_HOLD" if position_allowed else
               "AB_MEASURED_BRAKING_ONLY_SCAN_SITE_OR_SUPPORT_NOT_CLEAR",
        velocity_source="actual_measured_root_link_linear_velocity",
        measured_pose=list(pose), origin_pose=list(origin_pose), target_yaw_rad=target_yaw,
        measured_world_velocity_mps=list(linear_velocity), world_error_m=error,
        measured_drift_m=drift, position_reference_allowed=position_allowed,
        braking_only=not position_allowed, reference_world_velocity_mps=reference,
        world_bias_correction_mps=list(proposed), integration_dt_s=integration_dt,
        integral_reset_reason=None if same_site else "NEW_OR_STALE_SITE_EPOCH_OR_GENERATION",
        integral_antiwindup=antiwindup, world_command_mps=world,
        unbounded_body_command_mps=unbounded_body,
        measured_radial_velocity_mps=radial_speed, predicted_drift_for_yaw_tuning_m=predicted,
        yaw_scale=yaw_scale, yaw_error_rad=yaw_error,
        command=[*bounded_body, yaw])
    return control
