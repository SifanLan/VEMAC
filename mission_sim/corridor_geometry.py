"""Observed rectangular corridor candidates, never physical execution authority.

The envelopes are commissioned nominal candidates. Rejected occupancy means
the declared conservative envelope is not admitted, not mechanical impossibility.
No map is created and no locomotion, terrain, contact or stopping certificate is
produced. The caller must retain the same measured exemption anchor for a job.
"""
from __future__ import annotations

import copy
import math

from .configuration_space import _ObservedRectanglePlanner, _angle, _number, _pose


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _rectangle(planner, pose, padding=0.):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    x += c*planner.offset[0]-s*planner.offset[1]
    y += s*planner.offset[0]+c*planner.offset[1]
    hl, hw = planner.length/2+planner.margin+padding, planner.width/2+planner.margin+padding
    return [(x+c*a-s*b, y+s*a+c*b) for a, b in ((-hl,-hw), (hl,-hw), (hl,hw), (-hl,hw))]


def _cell_inside(key, resolution, planner, pose):
    """Intersecting a body is insufficient: the whole cell must be inside."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    x += c*planner.offset[0]-s*planner.offset[1]
    y += s*planner.offset[0]+c*planner.offset[1]
    return all(abs(c*(px-x)+s*(py-y)) <= planner.length/2+planner.margin+1e-10
               and abs(-s*(px-x)+c*(py-y)) <= planner.width/2+planner.margin+1e-10
               for px in (key[0]*resolution, (key[0]+1)*resolution)
               for py in (key[1]*resolution, (key[1]+1)*resolution))


def _heartbeat(heartbeat, now, ttl, carrier=None, epoch=None):
    if not isinstance(heartbeat, dict):
        return False
    stamp = heartbeat.get("time")
    return bool(heartbeat.get("fresh") is True and heartbeat.get("active_carrier") is True
                and isinstance(heartbeat.get("evidence_id"), str) and heartbeat["evidence_id"]
                and _finite(stamp) and -1e-9 <= now-stamp <= ttl+1e-9
                and (carrier is None or heartbeat.get("carrier") == carrier)
                and (epoch is None or heartbeat.get("epoch") == epoch))


def _sweep(grid, resolution, envelope, start, displacement, yaw_delta, *, now, ttl,
           map_revision, fixed_unknown_exemption, static_observed_support,
           carrier_heartbeat, epoch, ground_tolerance_m, support_bounds_xy, max_samples,
           pose_at=None, translation_length_m=None):
    if not isinstance(grid, dict) or any(not isinstance(row, dict) or not isinstance(key, tuple)
            or len(key) != 2 or any(isinstance(v, bool) or not isinstance(v, int) for v in key)
            for key, row in grid.items()):
        raise ValueError("Observed grid must map integer (ix,iy) keys to cell records")
    # Reuse SAT geometry without the SE2 searcher's eager full-grid freshness
    # classification. This audit independently classifies only swept cells.
    planner = _ObservedRectanglePlanner({}, resolution, envelope, now, ttl)
    ground_tolerance_m = _number(ground_tolerance_m, "ground_tolerance_m")
    if not isinstance(static_observed_support, bool):
        raise ValueError("static_observed_support must be explicit bool")
    if isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples < 1:
        raise ValueError("max_samples must be positive integer")
    exemption = None
    exemption_raster = None
    shadow_policy = "whole_cell_inside_fixed_body"
    if fixed_unknown_exemption is not None:
        if not isinstance(fixed_unknown_exemption, dict):
            raise ValueError("Fixed exemption requires measured pose and declared envelope")
        exemption = (_ObservedRectanglePlanner({}, resolution, fixed_unknown_exemption["envelope"], now, ttl),
                     _pose(fixed_unknown_exemption["pose"]))
        shadow_policy = fixed_unknown_exemption.get("unknown_cell_policy", "whole_cell_inside_fixed_body")
        if shadow_policy not in ("whole_cell_inside_fixed_body", "fixed_initial_registered_raster"):
            raise ValueError("Unknown fixed body-shadow cell policy")
        if shadow_policy == "fixed_initial_registered_raster":
            # The measured starting body's own nominal grid cells are the
            # only exception. Do not inflate them by interval cover padding,
            # and do not let an arbitrary larger mask become free support.
            shadow_planner = exemption[0]
            if (abs(shadow_planner.length-planner.length)>1e-10 or
                    abs(shadow_planner.width-planner.width)>1e-10 or
                    abs(shadow_planner.margin-planner.margin)>1e-10 or
                    any(abs(a-b)>1e-10 for a,b in zip(shadow_planner.offset,planner.offset))):
                raise ValueError("Initial raster shadow must match the same registered envelope")
            exemption_raster = set(shadow_planner.footprint(exemption[1], 0.))
    bounds = None
    if support_bounds_xy is not None:
        if (not isinstance(support_bounds_xy, (tuple, list)) or len(support_bounds_xy) != 4
                or not all(_finite(v) for v in support_bounds_xy)
                or support_bounds_xy[0] >= support_bounds_xy[2] or support_bounds_xy[1] >= support_bounds_xy[3]):
            raise ValueError("Declared support bounds must be finite xmin,ymin,xmax,ymax")
        bounds = list(support_bounds_xy)
    distance = (math.hypot(*displacement) if translation_length_m is None else
                _number(translation_length_m, "translation_length_m"))
    bound = distance+planner.corner_radius*abs(yaw_delta)
    # Finer intervals reduce conservative padding near a narrow wall while
    # retaining the same continuous point-motion cover and occupied cells.
    count = max(1, math.ceil(bound/(resolution*.125)))
    base = {"status": "unknown", "candidate_only": True, "execution_authorized": False,
        "envelope_status": "commissioned_nominal_candidate_not_dynamic_certification",
        "map_revision": map_revision, "epoch": epoch, "frame": "map", "envelope": copy.deepcopy(planner.envelope),
        "start_pose": list(start), "end_pose": [start[0]+displacement[0], start[1]+displacement[1], _angle(start[2]+yaw_delta)],
        "distance_m": distance, "yaw_delta_rad": yaw_delta, "continuous_cover": "sampled_rectangles_expanded_by_interval_point_motion_bound",
        "sample_count": count+1, "maximum_between_sample_point_motion_m": bound/count,
        "fixed_unknown_exemption": copy.deepcopy(fixed_unknown_exemption),
        "unknown_shadow_policy": shadow_policy,
        "initial_shadow_raster_cells": len(exemption_raster) if exemption_raster is not None else None,
        "support_bounds_xy": bounds, "carrier_heartbeat": copy.deepcopy(carrier_heartbeat),
        "support_freshness_policy": "persistent_observed_static_support_and_live_carrier" if static_observed_support else "per_cell_ttl",
        "evidence_ids": [], "occupied_cells": 0, "unknown_or_stale_cells": 0,
        "blocked_cells": [], "missing_cells": [], "stale_cells": [], "first_blocked_pose": None,
        "limitations": ["Declared rigid rectangle only; moving legs/contact/friction/load and dynamics are not certified",
            "Blocked means not admitted under this envelope, not physical or global path impossibility",
            "Unknown support outside the one fixed current-body shadow is never inferred free",
            "No ordinary navigation, split resource, policy or backend transition authority is granted"]}
    if count+1 > max_samples:
        return {**base, "reason": "RECTANGULAR_SWEEP_SAMPLE_BUDGET_EXHAUSTED"}
    padding = bound/(2*count)
    live = _heartbeat(carrier_heartbeat, now, ttl, epoch=epoch)
    heartbeat_missing = (static_observed_support or carrier_heartbeat is not None) and not live
    evidence, occupied, missing, stale, exempted, historical = set(), {}, {}, set(), set(), set()
    checked = set()
    first_blocked_pose = None
    bounds_blocked = False
    swept_bounds = [math.inf, math.inf, -math.inf, -math.inf]
    for i in range(count+1):
        t = i/count
        pose = (pose_at(t) if pose_at is not None else
                (start[0]+displacement[0]*t, start[1]+displacement[1]*t, _angle(start[2]+yaw_delta*t)))
        corners = _rectangle(planner, pose, padding)
        swept_bounds = [min(swept_bounds[0], min(x for x, _ in corners)),
                        min(swept_bounds[1], min(y for _, y in corners)),
                        max(swept_bounds[2], max(x for x, _ in corners)),
                        max(swept_bounds[3], max(y for _, y in corners))]
        if bounds is not None and any(not (bounds[0]-1e-10 <= x <= bounds[2]+1e-10
                and bounds[1]-1e-10 <= y <= bounds[3]+1e-10) for x, y in _rectangle(planner, pose, padding)):
            bounds_blocked = True
            first_blocked_pose = first_blocked_pose or list(pose)
        for key in planner.footprint(pose, padding):
            if key in checked:
                continue
            checked.add(key)
            row = grid.get(key)
            # Positive observations are never hidden by time, self-occlusion,
            # other missing cells, or an exemption. Conflict is also positive.
            if row and (row.get("state") == "occupied" or row.get("conflict")):
                identifier = row.get("evidence_id")
                if isinstance(identifier, str) and identifier:
                    evidence.add(identifier)
                occupied[key] = {"cell": list(key), "reason": "conflict" if row.get("conflict") else "occupied",
                    "pose": list(pose), "fraction": t, "evidence_id": identifier}
                first_blocked_pose = first_blocked_pose or list(pose)
                continue
            # An explicit observation with bad time/height/citation is not an
            # unmeasured body shadow and cannot be repaired by this exemption.
            truly_unknown = row is None or (row.get("state") in (None, "unknown")
                and not any(field in row for field in ("time", "height", "evidence_id")))
            if truly_unknown and exemption is not None and (key in exemption_raster if exemption_raster is not None
                                                            else _cell_inside(key, resolution, *exemption)):
                exempted.add(key)
                continue
            reason = None
            if not row or row.get("state") != "free":
                reason = "unobserved"
            elif not isinstance(row.get("evidence_id"), str) or not row["evidence_id"]:
                reason = "uncited"
            elif not _finite(row.get("height", 0.)) or abs(row.get("height", 0.)) > ground_tolerance_m:
                reason = "invalid_flat_support_height"
            elif not _finite(row.get("time")) or now-row["time"] < -1e-9:
                reason = "invalid_or_future_time"
            elif now-row["time"] > ttl+1e-9 and not (static_observed_support and live):
                reason = "stale"
                stale.add(key)
            else:
                evidence.add(row["evidence_id"])
                if now-row["time"] > ttl+1e-9:
                    historical.add(key)
            if reason is not None:
                missing[key] = {"cell": list(key), "reason": reason, "pose": list(pose), "fraction": t}
    if live:
        evidence.add(carrier_heartbeat["evidence_id"])
    status = "blocked" if occupied or bounds_blocked else "unknown" if missing or heartbeat_missing else "clear"
    reason = ("OBSERVED_RECTANGULAR_SWEEP_INTERSECTS_POSITIVE_OCCUPANCY" if occupied else
              "RECTANGULAR_SWEEP_LEAVES_DECLARED_SUPPORT_BOUNDS" if bounds_blocked else
              "LIVE_CARRIER_EVIDENCE_REQUIRED" if heartbeat_missing else
              "RECTANGULAR_SWEEP_REQUIRES_OBSERVED_SUPPORT" if missing else "OBSERVED_RECTANGULAR_SWEEP_SUPPORTED")
    return {**base, "status": status, "reason": reason, "sample_padding_m": padding, "swept_bounds_xy": swept_bounds,
        "required_cells": len(checked), "occupied_cells": len(occupied), "unknown_or_stale_cells": len(missing),
        "blocked_cells": list(occupied.values())[:32], "missing_cells": list(missing.values())[:32],
        "stale_cells": [list(k) for k in sorted(stale)[:32]], "first_blocked_pose": first_blocked_pose,
        "fixed_unknown_exempted_cells": len(exempted),
        "fixed_unknown_exempted_cell_keys": [list(key) for key in sorted(exempted)[:32]],
        "shadow_is_observed_free": False, "persistent_observed_support_cells": len(historical),
        "details_truncated": len(occupied)>32 or len(missing)>32 or len(stale)>32,
        "evidence_ids": sorted(evidence)}


def assess_rectangular_sweep(grid, resolution, envelope, start_pose, *, distance_m=0., yaw_delta_rad=0.,
        now, ttl, map_revision, fixed_unknown_exemption=None, static_observed_support=False,
        carrier_heartbeat=None, epoch=None, ground_tolerance_m=.04, support_bounds_xy=None, max_samples=4096):
    """Three-state observation audit of straight forward/reverse OR a turn.

    ``fixed_unknown_exemption`` is optional ``{pose, envelope}``. Its pose must
    be the caller's measured original body shadow, retained across the action.
    The default only exempts whole cells inside that shadow. Explicit
    ``unknown_cell_policy='fixed_initial_registered_raster'`` instead allows
    cells intersecting the same registered starting envelope, without sample
    padding. Neither policy follows a sample or overrides positive evidence.
    ``support_bounds_xy`` is an optional disclosed caller support prior, not a
    new observation. Both occupied and conflicted cells always reject.
    """
    start = _pose(start_pose)
    if not _finite(distance_m) or not _finite(yaw_delta_rad):
        raise ValueError("Motion must be finite")
    if distance_m and yaw_delta_rad:
        raise ValueError("Only straight translation or in-place turning is supported")
    result = _sweep(grid, resolution, envelope, start,
        (distance_m*math.cos(start[2]), distance_m*math.sin(start[2])), yaw_delta_rad,
        now=now, ttl=ttl, map_revision=map_revision, fixed_unknown_exemption=fixed_unknown_exemption,
        static_observed_support=static_observed_support, carrier_heartbeat=carrier_heartbeat, epoch=epoch,
        ground_tolerance_m=ground_tolerance_m, support_bounds_xy=support_bounds_xy, max_samples=max_samples)
    return {**result, "signed_distance_m": distance_m,
            "motion": "reverse" if distance_m < 0 else "forward" if distance_m > 0 else "in_place_turn" if yaw_delta_rad else "stationary"}


def assess_pose_sweep(grid, resolution, envelope, start_pose, end_pose, *, now, ttl, map_revision,
        fixed_unknown_exemption=None, static_observed_support=False, carrier_heartbeat=None,
        epoch=None, ground_tolerance_m=.04, support_bounds_xy=None, max_samples=4096):
    """Linear XY and shortest-angle yaw interpolation, not a body-twist arc."""
    start, end = _pose(start_pose), _pose(end_pose)
    result = _sweep(grid, resolution, envelope, start, (end[0]-start[0], end[1]-start[1]),
        _angle(end[2]-start[2]), now=now, ttl=ttl, map_revision=map_revision,
        fixed_unknown_exemption=fixed_unknown_exemption, static_observed_support=static_observed_support,
        carrier_heartbeat=carrier_heartbeat, epoch=epoch, ground_tolerance_m=ground_tolerance_m,
        support_bounds_xy=support_bounds_xy, max_samples=max_samples)
    return {**result, "motion": "linear_pose_interpolation"}


def assess_twist_sweep(grid, resolution, envelope, start_pose, body_twist, duration_s, *,
        now, ttl, map_revision, fixed_unknown_exemption=None, static_observed_support=False,
        carrier_heartbeat=None, epoch=None, ground_tolerance_m=.04, support_bounds_xy=None, max_samples=4096):
    """Exact constant body-frame [vx,vy,wz] SE2 arc; every axis is audited.

    The point-motion bound uses travelled arc length, NOT endpoint chord. It
    covers mixed translation/rotation and lateral velocity without mistaking
    the linear endpoint interpolation for the commanded physical arc.
    """
    start = _pose(start_pose)
    if not isinstance(body_twist, (list, tuple)) or len(body_twist) != 3 or not all(_finite(v) for v in body_twist):
        raise ValueError("Body twist requires finite vx,vy,wz")
    duration = _number(duration_s, "duration_s")
    vx, vy, wz = body_twist
    angle, travel = wz*duration, math.hypot(vx, vy)*duration
    if not _finite(angle) or not _finite(travel):
        raise ValueError("Twist motion bound must be finite")
    def pose_at(t):
        elapsed, theta = duration*t, angle*t
        sinc = math.sin(theta)/theta if theta else 1.
        cosc = 2*math.sin(theta/2)**2/theta if theta else 0.
        dx, dy = elapsed*(vx*sinc-vy*cosc), elapsed*(vx*cosc+vy*sinc)
        c, s = math.cos(start[2]), math.sin(start[2])
        return start[0]+c*dx-s*dy, start[1]+s*dx+c*dy, _angle(start[2]+theta)
    end = pose_at(1.)
    result = _sweep(grid, resolution, envelope, start, (end[0]-start[0], end[1]-start[1]), angle,
        now=now, ttl=ttl, map_revision=map_revision, fixed_unknown_exemption=fixed_unknown_exemption,
        static_observed_support=static_observed_support, carrier_heartbeat=carrier_heartbeat,
        epoch=epoch, ground_tolerance_m=ground_tolerance_m, support_bounds_xy=support_bounds_xy,
        max_samples=max_samples, pose_at=pose_at, translation_length_m=travel)
    return {**result, "motion": "exact_constant_body_twist_SE2", "body_twist": list(body_twist), "duration_s": duration}


def _disjoint(rectangle_a, rectangle_b):
    for corners in (rectangle_a, rectangle_b):
        for first, second in zip(corners, corners[1:]+corners[:1]):
            axis = (first[1]-second[1], second[0]-first[0])
            a = [x*axis[0]+y*axis[1] for x, y in rectangle_a]
            b = [x*axis[0]+y*axis[1] for x, y in rectangle_b]
            if max(a) < min(b)-1e-10 or max(b) < min(a)-1e-10:
                return True
    return False


def assess_longitudinal_split(grid, resolution, envelopes, combined_pose, initial_module_poses,
        separation_target_poses, *, now, ttl, map_revision, minimum_peer_distance_m,
        carrier_heartbeat, epoch=None, static_observed_support=False, tracking_margin_m=0.,
        lateral_tolerance_m=0., alignment_tolerance_rad=0., ground_tolerance_m=.04,
        support_bounds_xy=None, max_samples=4096,
        native_withdrawal_end_margin_m=.40, native_withdrawal_half_width_m=.40,
        native_tube_required=True):
    """Audit caller-supplied REAL native split poses and outward withdrawals.

    Initial module states must come from docking_geometry.split_poses_from_combined;
    targets must be the existing native separation targets. This function does
    not manufacture either, alter their clearance, or grant split authority.
    Current AB's fixed nominal shadow is the only unknown-support exemption.
    Native latch overlap is confined to monotonically outward separation; the
    final root reserve and padded nonoverlap are checked independently.
    An explicit demonstration profile may retain the additional native tube
    as a diagnostic while admitting only the actual AB/module swept bodies.
    """
    if not isinstance(native_tube_required, bool):
        raise ValueError("native_tube_required must be a boolean")
    combined = _pose(combined_pose)
    reserve = _number(minimum_peer_distance_m, "minimum_peer_distance_m", positive=True)
    margin = _number(tracking_margin_m, "tracking_margin_m")
    lateral = _number(lateral_tolerance_m, "lateral_tolerance_m")
    alignment = _number(alignment_tolerance_rad, "alignment_tolerance_rad")
    end_margin = _number(native_withdrawal_end_margin_m, "native_withdrawal_end_margin_m")
    half_width = _number(native_withdrawal_half_width_m, "native_withdrawal_half_width_m")
    if end_margin < .40 or half_width < .40:
        raise ValueError("Original native withdrawal end margin and half width cannot be reduced below .40m")
    starts = {a: _pose(initial_module_poses[a].get("pose") if isinstance(initial_module_poses[a], dict)
                        else initial_module_poses[a]) for a in ("A", "B")}
    targets = {a: _pose(separation_target_poses[a].get("pose") if isinstance(separation_target_poses[a], dict)
                         else separation_target_poses[a]) for a in ("A", "B")}
    heading = math.cos(combined[2]), math.sin(combined[2])
    def project(pose):
        dx, dy = pose[0]-combined[0], pose[1]-combined[1]
        return dx*heading[0]+dy*heading[1], -dx*heading[1]+dy*heading[0]
    rejected = []
    target_axes = {a: project(targets[a]) for a in ("A", "B")}
    if (abs(target_axes["A"][0]+target_axes["B"][0]) > 1e-8
            or any(abs(target_axes[a][1]) > 1e-8 or abs(_angle(targets[a][2]-combined[2])) > 1e-8 for a in ("A", "B"))):
        rejected.append("not_original_symmetric_native_separation_targets")
    for actor, sign in (("A", 1.), ("B", -1.)):
        source, target = project(starts[actor]), project(targets[actor])
        if (sign*source[0] <= 0 or sign*(target[0]-source[0]) < -1e-9
                or max(abs(source[1]), abs(target[1])) > lateral+1e-9
                or any(abs(_angle(pose[2]-combined[2])) > alignment+1e-9 for pose in (starts[actor], targets[actor]))):
            rejected.append(actor+"_not_native_coaxial_outward_withdrawal")
    delta = {a: [targets[a][j]-starts[a][j] for j in (0, 1)] for a in ("A", "B")}
    origin = [starts["A"][j]-starts["B"][j] for j in (0, 1)]
    # Independent progress is allowed: checking all four corners of this
    # affine derivative bounds every ordering of the two withdrawals.
    for ta in (0., 1.):
        for tb in (0., 1.):
            pair = [origin[j]+ta*delta["A"][j]-tb*delta["B"][j] for j in (0, 1)]
            if sum(pair[j]*delta["A"][j] for j in (0, 1)) < -1e-10 or sum(pair[j]*delta["B"][j] for j in (0, 1)) > 1e-10:
                rejected.append("pair_distance_not_monotonic_for_independent_withdrawals")
    final_distance = math.dist(targets["A"][:2], targets["B"][:2])
    if final_distance-2*margin < reserve-1e-9:
        rejected.append("terminal_peer_reserve_with_tracking_margin")
    padded = {a: {**envelopes[a], "margin_m": envelopes[a].get("margin_m", 0.)+margin} for a in ("A", "B")}
    planners = {a: _ObservedRectanglePlanner({}, resolution, padded[a], now, ttl) for a in ("A", "B")}
    if not _disjoint(_rectangle(planners["A"], targets["A"]), _rectangle(planners["B"], targets["B"])):
        rejected.append("terminal_padded_module_rectangles_overlap")
    # Preserve the OLD current-body unknown shadow (half-length.40/width.34),
    # rather than silently expanding it to a longer nominal AB candidate.
    shadow = {"length_m": .80, "width_m": .68,
        "source": "original_native_current_AB_unknown_shadow_not_a_future_support_exemption"}
    shared = dict(now=now, ttl=ttl, map_revision=map_revision, epoch=epoch,
        fixed_unknown_exemption={"pose": list(combined), "envelope": shadow},
        static_observed_support=static_observed_support, carrier_heartbeat=carrier_heartbeat,
        ground_tolerance_m=ground_tolerance_m, support_bounds_xy=support_bounds_xy, max_samples=max_samples)
    reports = {"AB_current": _sweep(grid, resolution, envelopes["AB"], combined, (0.,0.), 0., **shared)}
    # Preserve the original _withdrawal_measurement declaration independently
    # of the potentially smaller nominal body envelopes: original reach is
    # .5*split_clearance_distance+.40 and original lateral half-width is.40.
    native_tube = {"length_m": 2*(max(abs(target_axes[a][0]) for a in ("A", "B"))+end_margin),
        "width_m": 2*half_width, "source": "original_native_longitudinal_withdrawal_tube_not_dynamic_certification"}
    reports["native_withdrawal_tube"] = _sweep(grid, resolution, native_tube, combined, (0.,0.), 0., **shared)
    for actor in ("A", "B"):
        # Native targets correct only the explicitly bounded tiny lateral root
        # offset. The whole actual start-to-target segment is still swept.
        reports[actor+"_withdrawal"] = _sweep(grid, resolution, padded[actor], starts[actor], delta[actor], 0., **shared)
    admission_names = [name for name in reports
                       if native_tube_required or name != "native_withdrawal_tube"]
    admission_reports = [reports[name] for name in admission_names]
    live = _heartbeat(carrier_heartbeat, now, ttl, carrier="AB", epoch=epoch)
    status = ("blocked" if rejected or any(r["status"] == "blocked" for r in admission_reports) else
              "unknown" if not live or any(r["status"] == "unknown" for r in admission_reports) else "clear")
    return {"status": status, "reason": "LONGITUDINAL_SPLIT_GEOMETRY_NOT_ADMITTED" if status == "blocked" else
        "LONGITUDINAL_SPLIT_NEEDS_OBSERVED_SUPPORT_OR_LIVE_AB_EVIDENCE" if status == "unknown" else "OBSERVED_LONGITUDINAL_NATIVE_SPLIT_SWEEPS_SUPPORTED",
        "candidate_only": True, "execution_authorized": False,
        "envelope_status": "commissioned_nominal_candidate_not_dynamic_certification",
        "map_revision": map_revision, "epoch": epoch, "combined_pose": list(combined),
        "initial_module_poses": {a: list(starts[a]) for a in starts},
        "separation_target_poses": {a: list(targets[a]) for a in targets},
        "rejected_checks": sorted(set(rejected)), "assessments": reports,
        "evidence_ids": sorted({i for r in reports.values() for i in r["evidence_ids"]}),
        "carrier_heartbeat": copy.deepcopy(carrier_heartbeat), "live_AB_carrier_evidence": live,
        "initial_root_distance_m": math.hypot(*origin), "terminal_root_distance_m": final_distance,
        "minimum_terminal_root_distance_with_tracking_margin_m": final_distance-2*margin,
        "minimum_peer_distance_m": reserve, "tracking_margin_m": margin,
        "native_withdrawal_end_margin_m": end_margin, "native_withdrawal_half_width_m": half_width,
        "native_tube_required": native_tube_required,
        "admission_assessments": admission_names,
        "diagnostic_only_assessments": [] if native_tube_required else ["native_withdrawal_tube"],
        "native_tube_scope": ("additional_original_native_clearance_required" if native_tube_required else
            "explicit_demo_extra_tube_diagnostic_only; actual_AB_and_module_sweeps_remain_required"),
        "native_overlap_scope": "existing_coaxial_latch_separation_only; no ordinary peer exemption",
        "limitations": ["Caller must bind initial/target poses to actual docking geometry and original native split parameters",
            "Health, measured stop, same level/full support bounds, epoch/grants and live executor checks remain mandatory",
            "Does not reduce full-circle split admission, ordinary navigation/scan/peer limits or grant motion",
            "Nominal rectangular geometry is neither whole-body dynamics nor physical impossibility proof"]}
