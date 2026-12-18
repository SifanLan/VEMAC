"""Pure ordinary wheel-half polyline tracking; grants no motion authority.

All positions and velocities are measured inputs. This module neither imports
a map/executor nor changes a pose, waypoint, grant or observation. The caller
must retain its existing topology, health, path, support, peer and actual-motion
guards. The returned command is a bounded steering proposal, not a stopping
distance or policy-performance certificate.
"""
from __future__ import annotations

import math


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _vector(value, size):
    return isinstance(value, (list, tuple)) and len(value) == size and all(_number(v) for v in value)


def _clip(value, limit):
    return max(-limit, min(limit, value))


def _wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def wheel_path_tracking(*, actor, pose, linear_velocity, yaw_rate, waypoints, index,
                        forward_speed, dt, now, job_id, epoch, generation, previous=None,
                        neutral_forward_m_s=0., waypoint_yaws=None):
    """Return a control dict, also used as ``previous`` on the next update.

    ``forward_speed`` is the nonnegative speed already admitted by the caller.
    Steering uses one FIXED waypoints[index-1] -> waypoints[index] segment.
    A 2*actual-planar-speed lookahead is bounded to [.25, .65] metres and never
    advances across the segment endpoint. The original angular limit is .5.

    Heading I contributes at most .2 rad/s. It is cleared on a changed job,
    actor, epoch, generation, segment, reversed/stale clock or heading-error sign
    crossing. It does not accumulate on the first sample, a repeated timestamp,
    dt=0, |error|>.35 or saturation in the direction of the error. Every input
    must be finite; unavailable feedback produces a zero proposal and no saved I.

    Forward PI uses the existing measured hold tuning (.65 P, 3 I, .12 neutral
    limit), but the absolute command cap is exactly the caller's already
    admitted ``forward_speed``. A zero cap permits no translation. A negative
    proposal stays within the same cap and is not reverse-path permission;
    stopping under a zero cap remains the caller's existing hold responsibility.
    The caller may seed only a neutral scalar valid in its current scope.
    Optional SE(2) yaws are a previously admitted forward-only planner path.
    They are interpolated continuously along the fixed segment, with bounded
    cross-track correction; a fine path pose never asks for an in-place turn.
    """
    control = {"source": "ordinary_wheel_fixed_segment_actual_feedback_heading_PI_no_strafe",
               "valid": False, "velocity_feedback_valid": False, "time": now if _number(now) else None,
               "candidate_only": True, "execution_authorized": False,
               "command": [0., 0., 0.], "heading_integral_rad_s": 0.,
               "forward_bias_correction_mps": 0.,
               "integration_dt_s": 0., "angular_command_limit_rad_s": .5,
               "heading_integral_limit_rad_s": .2, "integral_reset_reason": "INVALID_FEEDBACK_OR_SCOPE"}
    scope_valid = (actor in ("A", "B") and isinstance(job_id, str) and bool(job_id)
                   and isinstance(epoch, int) and not isinstance(epoch, bool) and epoch >= 0
                   and isinstance(generation, int) and not isinstance(generation, bool) and generation >= 0)
    path_valid = (isinstance(waypoints, (list, tuple)) and isinstance(index, int)
                  and not isinstance(index, bool) and 1 <= index < len(waypoints))
    yaws_valid = (waypoint_yaws is None or (isinstance(waypoint_yaws, (tuple, list))
                  and isinstance(waypoints, (tuple, list)) and len(waypoint_yaws) == len(waypoints)
                  and all(map(_number, waypoint_yaws))))
    if not (scope_valid and path_valid and yaws_valid and _vector(pose, 3) and _vector(linear_velocity, 3)
            and _number(yaw_rate) and _number(forward_speed) and forward_speed >= 0
            and _number(neutral_forward_m_s)
            and _number(dt) and dt >= 0 and _number(now)
            and _vector(waypoints[index-1], 2) and _vector(waypoints[index], 2)):
        control["reason"] = "WHEEL_PATH_TRACKING_REQUIRES_FINITE_ACTUAL_FEEDBACK_AND_OWNED_SEGMENT"
        return control
    start, end = list(waypoints[index-1]), list(waypoints[index])
    dx, dy = end[0]-start[0], end[1]-start[1]
    length = math.hypot(dx, dy)
    if length <= 1e-9:
        control["reason"] = "WHEEL_PATH_TRACKING_REQUIRES_NONZERO_SEGMENT"
        return control
    tangent = [dx/length, dy/length]
    normal = [-tangent[1], tangent[0]]
    offset = [pose[i]-start[i] for i in (0, 1)]
    raw_progress = sum(offset[i]*tangent[i] for i in (0, 1))
    progress = max(0., min(length, raw_progress))
    actual_speed = math.hypot(*linear_velocity[:2])
    lookahead = max(.25, min(.65, 2.*actual_speed))
    carrot_progress = min(length, progress+lookahead)
    carrot = [start[i]+carrot_progress*tangent[i] for i in (0, 1)]
    carrot_delta = [carrot[i]-pose[i] for i in (0, 1)]
    segment_heading = math.atan2(dy, dx)
    desired_heading = (math.atan2(carrot_delta[1], carrot_delta[0])
                       if math.hypot(*carrot_delta) > 1e-9 else segment_heading)
    yaw_reference = None
    if waypoint_yaws is not None:
        yaw_reference = waypoint_yaws[index-1]+(carrot_progress/length)*_wrap(
            waypoint_yaws[index]-waypoint_yaws[index-1])
        cross_track = sum(offset[i]*normal[i] for i in (0, 1))
        correction = _clip(math.atan2(-cross_track, lookahead), .30)
        desired_heading = _wrap(yaw_reference+correction)
    error = _wrap(desired_heading-pose[2])
    scope = [job_id, actor, epoch, generation, index, start, end]
    if waypoint_yaws is not None:
        scope.append(list(waypoint_yaws[index-1:index+1]))
    previous = previous if isinstance(previous, dict) else {}
    integral, integration_dt, reset_reason = 0., 0., "NEW_TRACKING_SCOPE"
    previous_valid = (previous.get("valid") is True and previous.get("scope") == scope
                      and _number(previous.get("time"))
                      and _number(previous.get("heading_integral_rad_s"))
                      and _number(previous.get("heading_error_rad")))
    feedback_dt = 0.
    forward_reset = "NEW_TRACKING_SCOPE"
    forward_correction = _clip(neutral_forward_m_s, .12)
    if previous_valid:
        elapsed = now-previous["time"]
        if elapsed < 0:
            reset_reason = "CLOCK_REVERSED"
            forward_reset = reset_reason
        elif elapsed > max(.1, 3.*dt):
            reset_reason = "ACTUAL_FEEDBACK_GAP"
            forward_reset = reset_reason
        else:
            feedback_dt = min(dt, elapsed) if elapsed > 0 and dt > 0 else 0.
            if _number(previous.get("forward_bias_correction_mps")):
                forward_correction = _clip(previous["forward_bias_correction_mps"], .12)
                forward_reset = None
            else:
                forward_reset = "MISSING_PREVIOUS_FORWARD_STATE"
            if previous["heading_error_rad"]*error < 0:
                reset_reason = "HEADING_ERROR_SIGN_CHANGED"
            else:
                integral = _clip(previous["heading_integral_rad_s"], .2)
                reset_reason = None
                integration_dt = feedback_dt
    proposed = integral
    large_error = abs(error) > .35
    if not large_error:
        proposed = _clip(integral+.8*integration_dt*error, .2)
    else:
        integration_dt = 0.
    proportional, damping = 1.8*error, -.3*yaw_rate
    unbounded = proportional+damping+proposed
    antiwindup = abs(unbounded) > .5 and unbounded*error > 0
    if antiwindup:
        proposed = integral
        integration_dt = 0.
    angular = _clip(proportional+damping+proposed, .5)
    reference_forward = forward_speed*max(0., math.cos(error))
    actual_forward = math.cos(pose[2])*linear_velocity[0]+math.sin(pose[2])*linear_velocity[1]
    velocity_error = reference_forward-actual_forward
    forward_proposed = _clip(forward_correction+3.*feedback_dt*velocity_error, .12)
    forward_limit = forward_speed
    forward_unbounded = reference_forward+.65*velocity_error+forward_proposed
    forward_antiwindup = abs(forward_unbounded) > forward_limit and forward_unbounded*velocity_error > 0.
    if forward_antiwindup:
        forward_proposed = forward_correction
    forward = _clip(reference_forward+.65*velocity_error+forward_proposed, forward_limit)
    control.update(valid=True, velocity_feedback_valid=True, reason="BOUNDED_FIXED_SEGMENT_TRACKING_PROPOSAL",
        scope=scope, segment_start_xy=start, segment_end_xy=end, segment_index=index,
        segment_length_m=length, segment_heading_rad=segment_heading,
        segment_projection_distance_m=progress, segment_raw_projection_distance_m=raw_progress,
        cross_track_error_m=sum(offset[i]*normal[i] for i in (0, 1)),
        measured_normal_velocity_m_s=sum(linear_velocity[i]*normal[i] for i in (0, 1)),
        measured_tangential_velocity_m_s=sum(linear_velocity[i]*tangent[i] for i in (0, 1)),
        actual_planar_speed_m_s=actual_speed, measured_world_velocity_m_s=list(linear_velocity),
        measured_yaw_rate_rad_s=yaw_rate, measured_pose=list(pose),
        feedback_source="actual_measured_root_link_world_linear_velocity_and_yaw_rate",
        lookahead_m=lookahead, carrot_xy=carrot, carrot_progress_m=carrot_progress,
        desired_heading_rad=desired_heading, heading_error_rad=error,
        planner_yaw_reference_rad=yaw_reference,
        heading_reference_source="admitted_forward_SE2_path" if waypoint_yaws is not None else "fixed_XY_segment_carrot",
        heading_proportional_rad_s=proportional, heading_damping_rad_s=damping,
        heading_integral_rad_s=proposed, integration_dt_s=integration_dt,
        integral_reset_reason=reset_reason, integral_frozen_for_large_error=large_error,
        integral_saturation_antiwindup=antiwindup,
        measured_forward_velocity_mps=actual_forward, reference_forward_velocity_mps=reference_forward,
        forward_velocity_error_mps=velocity_error, forward_bias_correction_mps=forward_proposed,
        forward_bias_reset_reason=forward_reset, forward_command_limit_mps=forward_limit,
        forward_correction_limit_mps=.12, neutral_forward_seed_m_s=_clip(neutral_forward_m_s, .12),
        forward_integration_dt_s=0. if forward_antiwindup else feedback_dt,
        forward_saturation_antiwindup=forward_antiwindup,
        admitted_forward_speed_input_m_s=forward_speed, body_lateral_command_m_s=0.,
        command=[forward, 0., angular])
    return control


def ordinary_turn_yaw_control(*, actor, pose, linear_velocity, yaw_rate, target_yaw,
                              anchor_pose, dt, now, job_id, epoch, generation,
                              segment_index, geometry_clear, previous=None,
                              continuous_heading_hold=False):
    """Pure yaw proposal for an already-owned ordinary A/B navigation turn.

    The caller keeps the original fixed-anchor forward PI and all geometry,
    actual-motion, terrain, peer, heartbeat and authority checks. Euclidean
    anchor error is diagnostic: a wheel-half cannot directly remove lateral
    error before turning. This helper grants no motion or geometry exception.

    BRAKING waits for actual speed<=.02 and |yaw_rate|<=.05 continuously .10s;
    the first verified sample contributes zero dwell. TURNING loses authority
    at speed>.04 or a non-clear caller geometry check. Within TURNING the
    heading drive fades linearly from full at .02 to zero at .04m/s; actual
    angular damping remains active. Only a previously TURNING state can return
    READY_FOR_FOLLOWING at |heading error|<=.25, |yaw_rate|<=.10 and speed<=.02.
    A terminal arrival may retain the same bounded PI until its caller's
    unchanged arrival/dwell check completes (continuous_heading_hold=True).

    All constants here are control tuning, not hard geometric admission or a
    physical stopping certificate. A changing target_yaw is deliberately not
    a scope change; job/actor/authority/segment/fixed-anchor changes are.
    """
    control = {"source": "ordinary_wheel_turn_actual_stop_then_bounded_heading_PI",
               "valid": False, "velocity_feedback_valid": False,
               "candidate_only": True, "execution_authorized": False,
               "time": now if _number(now) else None, "phase": "BRAKING",
               "command_yaw": 0., "scope": None, "settle_first_time": None,
               "settle_elapsed_s": 0., "heading_integral_rad_s": 0.,
               "integration_dt_s": 0., "yaw_authority": 0.,
               "phase_reset_reason": "INVALID_ACTUAL_FEEDBACK_OR_SCOPE",
               "heading_integral_reset_reason": "INVALID_ACTUAL_FEEDBACK_OR_SCOPE",
               "tuning": {"stop_speed_m_s": .02, "stop_yaw_rate_rad_s": .05,
                          "stop_dwell_s": .10, "turn_pause_speed_m_s": .04,
                          "heading_kp": 1.8, "heading_ki": .8,
                          "yaw_damping": .5, "heading_integral_cap_rad_s": .2,
                          "yaw_command_cap_rad_s": .5,
                          "release_heading_error_rad": .25,
                          "release_yaw_rate_rad_s": .10,
                          "release_speed_m_s": .02,
                          "scope": "control_tuning_not_geometric_admission_or_stop_certificate"}}
    scope_valid = (actor in ("A", "B") and isinstance(job_id, str) and bool(job_id)
                   and isinstance(epoch, int) and not isinstance(epoch, bool) and epoch >= 0
                   and isinstance(generation, int) and not isinstance(generation, bool) and generation >= 0
                   and isinstance(segment_index, int) and not isinstance(segment_index, bool)
                   and segment_index >= 0)
    if not (scope_valid and _vector(pose, 3) and _vector(anchor_pose, 3)
            and _vector(linear_velocity, 3) and _number(yaw_rate) and _number(target_yaw)
            and _number(dt) and dt >= 0 and _number(now)):
        control["reason"] = "TURN_REQUIRES_FINITE_ACTUAL_FEEDBACK_AND_OWNED_FIXED_ANCHOR"
        return control
    scope = [job_id, actor, epoch, generation, segment_index, list(anchor_pose)]
    speed = math.hypot(*linear_velocity[:2])
    error = _wrap(target_yaw-pose[2])
    geometry_ok = geometry_clear is True
    phases = ("BRAKING", "TURNING", "READY_FOR_FOLLOWING")
    previous = previous if isinstance(previous, dict) else {}
    prior_valid = (previous.get("valid") is True and previous.get("scope") == scope
                   and previous.get("phase") in phases and _number(previous.get("time"))
                   and _number(previous.get("heading_integral_rad_s"))
                   and _number(previous.get("heading_error_rad"))
                   and _number(previous.get("settle_elapsed_s"))
                   and (previous.get("settle_first_time") is None
                        or _number(previous.get("settle_first_time"))))
    phase, phase_reset, integral_reset = "BRAKING", "NEW_TURN_SCOPE", "NEW_TURN_SCOPE"
    integral, settle_first, settle_elapsed, elapsed = 0., None, 0., 0.
    continuous = False
    if prior_valid:
        elapsed = now-previous["time"]
        if elapsed < 0:
            phase_reset = integral_reset = "CLOCK_REVERSED"
        elif elapsed > max(.1, 3.*dt):
            phase_reset = integral_reset = "ACTUAL_FEEDBACK_GAP"
        else:
            continuous = True
            phase, phase_reset = previous["phase"], None
            integral = _clip(previous["heading_integral_rad_s"], .2)
            integral_reset = None
            settle_first = previous["settle_first_time"]
            settle_elapsed = previous["settle_elapsed_s"]
            if previous["heading_error_rad"]*error < 0:
                integral, integral_reset = 0., "HEADING_ERROR_SIGN_CHANGED"
    prior_phase = phase
    quiet = speed <= .02 and abs(yaw_rate) <= .05
    release = abs(error) <= .25 and abs(yaw_rate) <= .10 and speed <= .02
    if not geometry_ok:
        phase, phase_reset = "BRAKING", "CALLER_GEOMETRY_NOT_CLEAR"
        settle_first, settle_elapsed = None, 0.
    elif phase == "TURNING":
        if speed > .04:
            phase, phase_reset = "BRAKING", "MEASURED_TRANSLATION_REQUIRES_BRAKING"
            settle_first, settle_elapsed = None, 0.
        elif release and not continuous_heading_hold:
            phase = "READY_FOR_FOLLOWING"
    elif phase == "READY_FOR_FOLLOWING":
        if continuous_heading_hold and geometry_ok and speed <= .04:
            phase, phase_reset = "TURNING", "CONTINUE_FINAL_HEADING_HOLD"
        elif not release:
            phase, phase_reset = "BRAKING", "MEASURED_RELEASE_CONDITIONS_CHANGED"
            settle_first, settle_elapsed = None, 0.
    if phase == "BRAKING" and geometry_ok:
        if not quiet:
            settle_first, settle_elapsed = None, 0.
        elif settle_first is None or settle_first > now:
            settle_first, settle_elapsed = now, 0.
        elif continuous and elapsed > 0 and dt > 0:
            # No preceding interval is attributed to the first matching sample.
            settle_elapsed = max(0., now-settle_first)
            if settle_elapsed >= .10-1e-12:
                phase = "TURNING"
        elif continuous and elapsed > 0 and dt == 0:
            # An advancing clock with no physical step is not a continuous
            # dwell interval. Repeated callbacks at the same time just retain it.
            settle_first, settle_elapsed = now, 0.
    authority = max(0., min(1., (.04-speed)/.02)) if phase == "TURNING" else 0.
    integration_dt = (min(dt, elapsed) if continuous and elapsed > 0 and dt > 0
                      and phase == "TURNING" and prior_phase == "TURNING"
                      and authority >= 1.-1e-12 and integral_reset is None else 0.)
    proposed = _clip(integral+.8*integration_dt*error, .2)
    damping = -.5*yaw_rate
    drive = authority*(1.8*error+proposed)
    unbounded = drive+damping
    antiwindup = (phase == "TURNING" and abs(unbounded) > .5 and unbounded*error > 0)
    if antiwindup:
        proposed, integration_dt = integral, 0.
        drive = authority*(1.8*error+proposed)
    yaw = _clip(drive+damping, .5)
    anchor_error = [pose[i]-anchor_pose[i] for i in (0, 1)]
    anchor_distance = math.hypot(*anchor_error)
    radial = (sum(anchor_error[i]*linear_velocity[i] for i in (0, 1))/anchor_distance
              if anchor_distance > 1e-12 else 0.)
    control.update(valid=True, velocity_feedback_valid=True, scope=scope, phase=phase,
        reason=("WAITING_FOR_ACTUAL_STOP" if phase == "BRAKING" else
                "BOUNDED_ORDINARY_TURN" if phase == "TURNING" else "MEASURED_TURN_READY_FOR_FOLLOWING"),
        measured_pose=list(pose), anchor_pose=list(anchor_pose), target_yaw_rad=target_yaw,
        actual_planar_speed_m_s=speed, measured_yaw_rate_rad_s=yaw_rate,
        measured_world_velocity_m_s=list(linear_velocity), geometry_clear=geometry_ok,
        heading_error_rad=error, heading_integral_rad_s=proposed,
        continuous_heading_hold=bool(continuous_heading_hold),
        heading_integral_reset_reason=integral_reset, phase_reset_reason=phase_reset,
        settle_first_time=settle_first, settle_elapsed_s=settle_elapsed,
        quiet_stop_sample=quiet, release_conditions_met=release,
        integration_dt_s=integration_dt, integral_saturation_antiwindup=antiwindup,
        yaw_authority=authority, heading_drive_rad_s=drive, yaw_damping_rad_s=damping,
        command_yaw=yaw, measured_anchor_drift_m=anchor_distance,
        measured_outward_radial_velocity_m_s=radial,
        predicted_translation_increment_02s_m=.2*speed,
        predicted_outward_drift_increment_02s_m=.2*max(0., radial),
        anchor_error_role="diagnostic_only_not_direct_yaw_authority_multiplier",
        feedback_source="actual_measured_root_link_world_linear_velocity_and_yaw_rate")
    return control
