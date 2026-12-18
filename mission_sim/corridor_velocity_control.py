"""Bounded longitudinal feedback proposal; never corridor motion permission."""
from __future__ import annotations

import math


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _pose(value):
    return isinstance(value, (list, tuple)) and len(value) == 3 and all(_number(v) for v in value)


def _clip(value, limit):
    return max(-limit, min(limit, value))


def corridor_forward_velocity_control(*, nominal_forward_mps, measured_forward_mps,
        command_limit_mps, origin_pose, target_pose, purpose, job_id, epoch,
        generation, now, dt, previous=None):
    """Add a small measured-velocity integral to the unchanged position PD.

    The error is m/s, gain is 0.8/s, and the bounded integral is a command in
    m/s. It is neither a minimum-speed floor nor a fixed policy bias. The final
    output retains the caller's original speed cap. The caller must check its
    final commanded twist and actual inertia before committing this state.
    """
    result = {"source": "registered_AB_corridor_original_position_PD_plus_actual_forward_velocity_I",
        "valid": False, "candidate_only": True, "execution_authorized": False,
        "time": now if _number(now) else None, "command_forward_mps": 0.,
        "forward_bias_correction_mps": 0., "integration_dt_s": 0.,
        "integral_gain_per_s": .8, "reason": "CORRIDOR_FORWARD_REQUIRES_FINITE_ACTUAL_FEEDBACK_AND_SCOPE"}
    if not (all(_number(v) for v in (nominal_forward_mps, measured_forward_mps,
            command_limit_mps, now, dt)) and command_limit_mps > 0 and dt >= 0
            and _pose(origin_pose) and _pose(target_pose) and isinstance(purpose, str)
            and isinstance(job_id, str) and bool(job_id)
            and isinstance(epoch, int) and not isinstance(epoch, bool) and epoch >= 0
            and isinstance(generation, int) and not isinstance(generation, bool) and generation >= 0):
        return result
    scope = [job_id, "AB", epoch, generation, list(origin_pose), list(target_pose), purpose]
    previous = previous if isinstance(previous, dict) else {}
    when = previous.get("time")
    keep = (previous.get("valid") is True and previous.get("scope") == scope
        and _number(when) and 0 <= now-when <= max(.1, 3.*dt)
        and _number(previous.get("forward_bias_correction_mps")))
    integral_limit = min(.06, .5*command_limit_mps)
    integral = _clip(previous["forward_bias_correction_mps"], integral_limit) if keep else 0.
    # Sensor ingests may revisit the same physical control tick with dt=0.
    # Neither repeated calls nor the first/stale/changed primitive learn I.
    integration_dt = min(dt, now-when, .05) if keep and now > when else 0.
    nominal = _clip(nominal_forward_mps, command_limit_mps)
    error = nominal-measured_forward_mps
    proposed = _clip(integral+.8*integration_dt*error, integral_limit)
    unbounded = nominal+proposed
    antiwindup = abs(unbounded) > command_limit_mps and unbounded*(proposed-integral) > 0.
    if antiwindup:
        proposed = integral
        unbounded = nominal+proposed
    result.update(valid=True, scope=scope, reason="BOUNDED_CORRIDOR_LONGITUDINAL_ACTUAL_VELOCITY_COMPENSATION",
        nominal_position_PD_forward_mps=nominal, measured_forward_velocity_mps=measured_forward_mps,
        velocity_error_mps=error, forward_bias_correction_mps=proposed,
        correction_limit_mps=integral_limit, command_limit_mps=command_limit_mps,
        integral_antiwindup=antiwindup, integration_dt_s=integration_dt,
        integral_reset_reason=None if keep else "NEW_OR_STALE_JOB_SEGMENT_EPOCH_OR_GENERATION",
        command_forward_mps=_clip(unbounded, command_limit_mps))
    return result
