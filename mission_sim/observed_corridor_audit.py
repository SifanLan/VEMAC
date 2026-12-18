"""Offline ordering checks for the observed-corridor commissioning subsection.

The caller supplies same-run sensor receipts already checked against their raw
range/RGB/depth files (the existing sensor_file_audit ``verified`` mapping).
This function replays the original mapping journal through each cutoff and
recomputes geometry. Private scene bounds are used only by this offline audit.
It grants no action and makes no whole-mission or mechanical-impossibility claim.
"""
from __future__ import annotations

import math

from .corridor_geometry import assess_longitudinal_split, assess_rectangular_sweep
from .docking_geometry import load_docking_geometry


def _finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _pose(x):
    return isinstance(x, (list, tuple)) and len(x) == 3 and all(_finite(v) for v in x)


def _inside(pose, bounds, envelope, margin=0.):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    hx = abs(c)*(envelope["length_m"]/2+margin)+abs(s)*(envelope["width_m"]/2+margin)
    hy = abs(s)*(envelope["length_m"]/2+margin)+abs(c)*(envelope["width_m"]/2+margin)
    return (bounds[0]-1e-6 <= pose[0]-hx and pose[0]+hx <= bounds[2]+1e-6
            and bounds[1]-1e-6 <= pose[1]-hy and pose[1]+hy <= bounds[3]+1e-6)


def _prefix(updates, sensors, stamp, revision):
    grid, resolution, latest, acquired = {}, None, None, set()
    previous = (-math.inf, -1)
    for update in updates() if callable(updates) else updates:
        if not _finite(update.get("time")) or not isinstance(update.get("map_revision"), int):
            raise ValueError("INVALID_MAPPING_CLOCK")
        if update["time"] < previous[0] or update["map_revision"] < previous[1]:
            raise ValueError("NONMONOTONIC_MAPPING_JOURNAL")
        previous = update["time"], update["map_revision"]
        if update["time"] > stamp or update["map_revision"] > revision:
            continue
        r = update.get("resolution_m")
        if not _finite(r) or r <= 0 or resolution is not None and r != resolution:
            raise ValueError("MAPPING_RESOLUTION_CHANGED")
        resolution, latest = r, update["map_revision"]
        for identifier in update.get("evidence_ids", []):
            raw = sensors.get(identifier)
            if raw is None or not _finite(raw.get("time")) or raw["time"] > update["time"]:
                raise ValueError("UNVERIFIED_OR_FUTURE_MAP_EVIDENCE")
            acquired.add(identifier)
        for cell in update.get("cells", []):
            for cited in [cell, cell.get("original_positive_evidence", {})]:
                identifier = cited.get("evidence_id")
                if not identifier:
                    continue
                raw = sensors.get(identifier)
                if (raw is None or not _finite(raw.get("time")) or raw["time"] > update["time"]
                        or not _finite(cited.get("time")) or cited["time"] > update["time"]
                        or abs(raw["time"]-cited["time"]) > 1e-8):
                    raise ValueError("UNVERIFIED_OR_FUTURE_MAP_EVIDENCE")
            grid[cell["ix"], cell["iy"]] = cell
    if latest != revision or resolution is None:
        raise ValueError("EVENT_MAP_REVISION_NOT_IN_PREFIX")
    return grid, resolution, acquired


def _measured_frame(frames, event, actor="AB", after=False):
    candidates = [f for f in frames if _finite(f.get("time"))
                  and (0 <= f["time"]-event["time"] <= .52 if after
                       else 0 <= event["time"]-f["time"] <= .52)
                  and f.get("robots", {}).get(actor, {}).get("active") is True
                  and f["robots"][actor].get("measured") is True]
    if not candidates:
        return None
    return min(candidates, key=lambda f: abs(f["time"]-event["time"]))


def audit_observed_corridor_order(episode, frames, events, mapping_updates, verified_sensors,
                                  *, ascent_completed_at, narrow_traversal=None):
    """Return an incomplete result until native separation AND narrow exit pass.

    ``narrow_traversal`` is the existing independently rescored per-actor
    corner_traversal output. No runtime stage-completed boolean substitutes for it.
    Raw receipt verification remains the existing evaluator's responsibility.
    """
    checks = {k: False for k in (
        "after_independently_verified_ascent", "actual_full_AB_inside_straight",
        "entry_positive_wall_evidence", "actual_stopped_AB_at_turn_assessment",
        "turn_uses_actual_AB_acquisition_after_entry",
        "both_registered_turns_recomputed_positive_blocked", "decision_matches_owned_native_split",
        "inside_preferred_or_prior_inside_positive_blocked", "native_withdrawal_recomputed_clear",
        "actual_native_separation_after_decision", "A_then_B_narrow_exit_independently_verified")}
    report = {"scope": "offline observed-corridor ordering only; verified raw receipts plus original map prefix",
              "full_mission_success_claim": False, "mechanical_impossibility_claim": False,
              "checks": checks, "ordered_reconfiguration_passed": False, "passed": False,
              "limits": ["Sparse recorded actual frames are not a continuous physical swept-body certificate.",
                         "Geometry is independently replayed with the declared nominal kernel, not a new plant model.",
                         "Verified sensor receipts must come from the existing same-run raw-file audit."]}
    try:
        config = episode["research_protocol"]["observed_corridor"]
        envelopes = config["geometry_envelopes"]
        straight = next(s["bounds_xy"] for s in episode["research_protocol"]["support_surfaces"]
                        if s["id"] == "upper_horizontal_corridor")
        rows = {kind: [e for e in events if e.get("type") == "corridor_"+kind]
                for kind in ("entered", "turn_constrained", "decision", "separated")}
        if any(len(value) != 1 for value in rows.values()):
            raise ValueError("MISSING_OR_DUPLICATE_CORRIDOR_WITNESS")
        entered, turn, decision, separated = [rows[k][0] for k in rows]
        checks["after_independently_verified_ascent"] = bool(
            _finite(ascent_completed_at) and ascent_completed_at <= entered["time"] <= turn["time"]
            <= decision["time"] < separated["time"] and entered["epoch"] == turn["epoch"] == decision["epoch"]
            and not any(e.get("type") == "skill_started" and e.get("skill") == "split"
                        and ascent_completed_at <= e["time"] < decision["time"] for e in events)
            and all(f.get("robots", {}).get("AB", {}).get("active") is True
                    for f in frames if ascent_completed_at <= f["time"] < decision["time"]))
        if not checks["after_independently_verified_ascent"]:
            raise ValueError("CORRIDOR_ORDER_OR_EPOCH_INVALID")
        ttl = episode.get("perception", {}).get("evidence_ttl", 15.)
        static = episode.get("perception", {}).get("static_observed_support", False)
        def replay(event):
            grid, resolution, acquired = _prefix(mapping_updates, verified_sensors, event["time"], event["map_revision"])
            live = [s for identifier, s in verified_sensors.items() if identifier in acquired
                    and s.get("carrier") == "AB" and s.get("actor") in ("A", "B")
                    and s.get("epoch") == event["epoch"] and _finite(s.get("time"))
                    and 0 <= event["time"]-s["time"] <= ttl]
            heartbeat = None if not live else {"carrier": "AB", "epoch": event["epoch"],
                "active_carrier": True, "fresh": True, "time": max(s["time"] for s in live),
                "evidence_id": max(live, key=lambda s: s["time"])["id"]}
            return grid, resolution, {"now": event["time"], "ttl": ttl,
                "map_revision": event["map_revision"], "epoch": event["epoch"],
                "static_observed_support": static, "carrier_heartbeat": heartbeat}
        def actual(event, inside=False):
            frame = _measured_frame(frames, event)
            if frame is None or frame.get("epoch") != event["epoch"] or not _pose(event.get("pose")):
                return None
            state = frame["robots"]["AB"]
            if (not _pose(state.get("pose")) or math.dist(state["pose"][:2], event["pose"][:2])
                    > .001+config.get("max_linear_speed_m_s", .12)*(event["time"]-frame["time"])):
                return None
            dyaw = state["pose"][2]-event["pose"][2]
            if abs(math.atan2(math.sin(dyaw), math.cos(dyaw))) > .001+.10*(event["time"]-frame["time"]):
                return None
            if inside and (not _inside(state["pose"], straight, envelopes["AB"])
                           or not _inside(event["pose"], straight, envelopes["AB"])):
                return None
            return state
        checks["actual_full_AB_inside_straight"] = actual(entered, inside=True) is not None
        grid, resolution, _ = replay(entered)
        slices = entered.get("observation", {}).get("slices", [])
        wall_keys = [tuple(k) for section in slices for k in section.get("wall_cells", [])]
        positive = lambda row: row and (row.get("state") == "occupied" or row.get("conflict"))
        wall_geometry = len(slices) == 3 and len(set(wall_keys)) == 6
        flank_half = envelopes["AB"]["length_m"]/2+resolution
        for section, offset in zip(slices, (-flank_half, 0., flank_half)):
            wall_geometry &= (_finite(section.get("longitudinal_offset_m"))
                              and abs(section["longitudinal_offset_m"]-offset) <= 1e-9)
            sides = []
            for key in section.get("wall_cells", []):
                dx, dy = (key[0]+.5)*resolution-entered["pose"][0], (key[1]+.5)*resolution-entered["pose"][1]
                c, s = math.cos(entered["pose"][2]), math.sin(entered["pose"][2])
                along, side = c*dx+s*dy, -s*dx+c*dy
                wall_geometry &= abs(along-offset) <= .5*resolution+1e-9 and .34 < abs(side) < .80
                sides.append(side)
            wall_geometry &= len(sides) == 2 and sides[0]*sides[1] < 0
        checks["entry_positive_wall_evidence"] = bool(wall_geometry and len(wall_keys) == 6
            and all(positive(grid.get(k)) for k in wall_keys)
            and entered.get("evidence_ids") and all(i in verified_sensors and verified_sensors[i]["time"] <= entered["time"]
                                                       for i in entered["evidence_ids"]))
        state = actual(turn, inside=True)
        checks["actual_stopped_AB_at_turn_assessment"] = bool(state
            and _finite(state.get("speed")) and state["speed"] <= .07
            and _finite(state.get("yaw_rate")) and abs(state["yaw_rate"]) <= .10)
        grid, resolution, common = replay(turn)
        heartbeat = common["carrier_heartbeat"]
        checks["turn_uses_actual_AB_acquisition_after_entry"] = bool(
            heartbeat and heartbeat["time"] > entered["time"])
        report["turn_post_entry_AB_sensor_id"] = heartbeat["evidence_id"] if heartbeat else None
        shadow = {"pose": turn["pose"], "envelope": {"length_m": .8, "width_m": .68,
                  "source": "fixed_current_body_unknown_shadow_only"}}
        turns = [assess_rectangular_sweep(grid, resolution, envelopes["AB"], turn["pose"],
                    yaw_delta_rad=sign*math.pi/2, fixed_unknown_exemption=shadow, **common) for sign in (1, -1)]
        checks["both_registered_turns_recomputed_positive_blocked"] = bool(
            turn.get("mechanical_impossibility_claim") is False
            and len(turn.get("assessments", [])) == 2
            and all(x.get("status") == "blocked" and x.get("occupied_cells", 0) > 0 for x in turn["assessments"])
            and all(x["status"] == "blocked" and x["occupied_cells"] > 0 for x in turns))
        report["recomputed_registered_turn_statuses"] = [x["status"] for x in turns]
        command, job_id = decision.get("command", {}), decision.get("job_id")
        starts = [e for e in events if e.get("type") == "skill_started" and e.get("job_id") == job_id]
        owned_frames = [f for f in frames if 0 <= f["time"]-decision["time"] <= .52
                        and f.get("epoch") == decision["epoch"]
                        and f.get("robots", {}).get("AB", {}).get("active") is True
                        and f["robots"]["AB"].get("measured") is True
                        and any(j.get("id") == job_id for j in f.get("active_jobs", []))]
        owned = min(owned_frames, key=lambda f: f["time"]) if owned_frames else None
        authority = (owned or {}).get("authority", {})
        jobs = [j for j in (owned or {}).get("active_jobs", []) if j.get("id") == job_id]
        checks["decision_matches_owned_native_split"] = bool(len(starts) == len(jobs) == 1
            and starts[0].get("skill") == command.get("skill") == "split" and starts[0].get("actor") == command.get("actor") == "AB"
            and starts[0].get("command") == command == jobs[0].get("command")
            and starts[0]["time"] == decision["time"] and command.get("expected_epoch") == decision["epoch"]
            and command.get("decision_id") and command.get("command_id")
            and set(jobs[0].get("resources", [])) == {"A", "B"}
            and all(authority.get("resources", {}).get(a) == job_id for a in ("A", "B"))
            and authority.get("epoch") == decision["epoch"]
            and any(g.get("job_id") == job_id and g.get("command_id") == command["command_id"]
                    and g.get("epoch") == decision["epoch"] and g.get("generation") == authority.get("generation")
                    and g.get("status") == "active" and g.get("kind") == "transition"
                    and g.get("actor") == "AB" and set(g.get("module_ids", [])) == {"A", "B"}
                    and _finite(g.get("granted_at")) and _finite(g.get("expires_at"))
                    and g["granted_at"] <= owned["time"] <= g["expires_at"]
                    for g in authority.get("active_grants", [])))
        def split_replay(event):
            state = actual(event)
            if state is None:
                return None
            grid, resolution, common = replay(event)
            initial = load_docking_geometry().split_poses_from_combined(state)
            half = episode.get("parameters", {}).get("split_clearance_distance", 1.1)/2
            p = event["pose"]
            targets = {a: [p[0]+sign*half*math.cos(p[2]), p[1]+sign*half*math.sin(p[2]), p[2]]
                       for a, sign in (("A", 1), ("B", -1))}
            parameters = episode.get("parameters", {})
            return assess_longitudinal_split(grid, resolution, envelopes, p, initial, targets, **common,
                minimum_peer_distance_m=parameters.get("minimum_separation", .60),
                tracking_margin_m=parameters.get("split_position_tolerance", .04),
                lateral_tolerance_m=parameters.get("split_position_tolerance", .04),
                alignment_tolerance_rad=parameters.get("split_alignment_tolerance", .10))
        split = split_replay(decision)
        checks["native_withdrawal_recomputed_clear"] = bool(split and split["status"] == "clear"
            and decision.get("measurement", {}).get("status") == "clear"
            and split["assessments"]["native_withdrawal_tube"]["status"] == "clear")
        native_tube = {"length_m": episode.get("parameters", {}).get("split_clearance_distance", 1.1)+.8,
                       "width_m": .8}
        inside = actual(decision, inside=True) is not None and _inside(decision["pose"], straight, native_tube)
        prior_blocked = False
        for frame in frames:
            if not turn["time"] <= frame["time"] < decision["time"]:
                continue
            public = frame.get("research_protocol", frame.get("flexible_topology", {}).get("research_protocol", {})).get("corridor", {})
            measurement = public.get("split_offer", {}).get("measurement", {})
            if measurement.get("status") != "blocked":
                continue
            probe = {"time": frame["time"], "epoch": frame["epoch"], "map_revision": measurement.get("map_revision"),
                     "pose": frame.get("robots", {}).get("AB", {}).get("pose")}
            if actual(probe, inside=True) is not None:
                replayed = split_replay(probe)
                prior_blocked |= bool(replayed and replayed["status"] == "blocked")
        checks["inside_preferred_or_prior_inside_positive_blocked"] = bool(
            decision.get("site") == "observed_corridor" and inside
            or decision.get("site") == "observed_retreat_site" and not inside and prior_blocked)
        results = [e for e in events if e.get("type") == "skill_result" and e.get("job_id") == job_id
                   and e.get("skill") == "split" and e.get("status") == "SUCCEEDED"]
        final_frames = [f for f in frames if 0 <= f["time"]-separated["time"] <= .52
                        and f.get("mode") == "SPLIT" and f.get("epoch") == separated["epoch"]
                        and all(f.get("robots", {}).get(a, {}).get("active") is True
                                and f["robots"][a].get("measured") is True for a in ("A", "B"))]
        final = min(final_frames, key=lambda f: f["time"]) if final_frames else None
        checks["actual_native_separation_after_decision"] = bool(len(results) == 1 and separated.get("result") == results[0]
            and decision["time"] < results[0]["time"] <= separated["time"]
            and separated["epoch"] == decision["epoch"]+1 and final and final.get("mode") == "SPLIT"
            and final.get("epoch") == separated["epoch"]
            and all(final.get("robots", {}).get(a, {}).get("active") is True
                    and final["robots"][a].get("measured") is True for a in ("A", "B"))
            and math.dist(final["robots"]["A"]["pose"][:2], final["robots"]["B"]["pose"][:2]) >= .60)
        narrow = narrow_traversal or {}
        a, b = narrow.get("A", {}), narrow.get("B", {})
        b_starts = [e["time"] for e in events if e.get("type") == "skill_started" and e.get("actor") == "B"
                    and e.get("skill") == "navigate" and e["time"] > separated["time"]]
        checks["A_then_B_narrow_exit_independently_verified"] = bool(a.get("passed") is True and b.get("passed") is True
            and _finite(a.get("exit_at")) and _finite(b.get("exit_at"))
            and separated["time"] < a["exit_at"] < b["exit_at"] and b_starts and min(b_starts) >= a["exit_at"])
        report["witness_times"] = {k: rows[k][0]["time"] for k in rows}
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        report["incomplete_reason"] = str(exc)
    report["ordered_reconfiguration_passed"] = all(v for k, v in checks.items() if k != "A_then_B_narrow_exit_independently_verified")
    report["passed"] = all(checks.values())
    return report
