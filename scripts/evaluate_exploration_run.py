#!/usr/bin/env python3
"""Offline map correctness and sampled-root diagnostics for exploration.

This evaluator is not imported by a controller. It uses the saved scene truth
only after a run to score coverage, physical-box false-free cells, and recorded
root clearance. These are bounded diagnostics, not raw-sensor reconstruction,
whole-body contact certification, or real SLAM validation.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
import json
import math
from pathlib import Path

BODY_Z_INTERVAL = (.10, .85)
BOUNDARY_EPSILON_M = 1e-6


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def blocked_xy(obstacles, x, y, padding=0.):
    # Ground-level robot body envelope. A door lintel at z>=2.2 is not a floor
    # obstacle. This is an explicit scoring model, not whole-body certification.
    return any(b["center"][2] + b["size"][2] / 2 >= .1
               and b["center"][2] - b["size"][2] / 2 <= .85
               and abs(x - b["center"][0]) <= b["size"][0] / 2 + padding + 1e-9
               and abs(y - b["center"][1]) <= b["size"][1] / 2 + padding + 1e-9
               for b in obstacles)


def ground_blocking_boxes(scene):
    """Boxes with positive overlap with the explicit ground-body z band."""
    low, high = BODY_Z_INTERVAL
    eps = BOUNDARY_EPSILON_M
    return [b for b in scene.get("obstacles", [])
            if b["center"][2] + b["size"][2] / 2 > low + eps
            and b["center"][2] - b["size"][2] / 2 < high - eps]


def point_box_signed_clearance(x, y, box):
    """Euclidean distance outside a rectangle; negative face depth inside."""
    dx = abs(x-box["center"][0])-box["size"][0]/2
    dy = abs(y-box["center"][1])-box["size"][1]/2
    return math.hypot(max(dx, 0.), max(dy, 0.)) + min(max(dx, dy), 0.)


def classify_center(boxes, x, y):
    eps = BOUNDARY_EPSILON_M
    inside = [b for b in boxes if abs(x-b["center"][0]) < b["size"][0]/2-eps
              and abs(y-b["center"][1]) < b["size"][1]/2-eps]
    if inside:
        return "strict_occupied", inside
    boundary = [b for b in boxes if abs(x-b["center"][0]) <= b["size"][0]/2+eps
                and abs(y-b["center"][1]) <= b["size"][1]/2+eps]
    return ("boundary_ambiguous", boundary) if boundary else ("strict_free", [])


def map_geometry_audit(scene, observed, resolution):
    """False-free cell-centre diagnostics without configuration-space inflation.

    A physically free floor point close to a wall, or in an unreachable region,
    is not falsely declared occupied merely because a robot cannot stand there.
    Thin obstacles lying entirely between cell centres are outside this metric.
    """
    boxes = ground_blocking_boxes(scene)
    xmin, ymin, xmax, ymax = scene["evaluation"]["bounds_xy"]
    eps = BOUNDARY_EPSILON_M
    reference = Counter()
    for ix in range(math.floor(xmin/resolution), math.ceil(xmax/resolution)):
        for iy in range(math.floor(ymin/resolution), math.ceil(ymax/resolution)):
            x, y = (ix+.5)*resolution, (iy+.5)*resolution
            if xmin+eps < x < xmax-eps and ymin+eps < y < ymax-eps:
                state, _ = classify_center(boxes, x, y)
                reference[state] += 1
    scored_free = false_free = boundary_free = outside_free = conflict_free = 0
    observed_occupied_centres = boundary_observed = 0
    examples = []
    for (ix, iy), c in observed.items():
        x, y = (ix+.5)*resolution, (iy+.5)*resolution
        is_free = c.get("state") == "free" and not c.get("conflict")
        if c.get("state") == "free" and c.get("conflict"):
            conflict_free += 1
        if not (xmin+eps < x < xmax-eps and ymin+eps < y < ymax-eps):
            outside_free += int(is_free)
            continue
        truth, hit = classify_center(boxes, x, y)
        if truth == "boundary_ambiguous":
            boundary_observed += 1
            boundary_free += int(is_free)
            continue
        observed_occupied_centres += int(truth == "strict_occupied")
        if is_free:
            scored_free += 1
            if truth == "strict_occupied":
                false_free += 1
                if len(examples) < 30:
                    examples.append({"ix": ix, "iy": iy, "xy": [round(x, 6), round(y, 6)],
                                     "blocking_boxes": [b.get("name", "unnamed") for b in hit],
                                     "box_interior_depths_m": [round(-point_box_signed_clearance(x, y, b), 6) for b in hit],
                                     "evidence_ids": c.get("evidence_ids", [c.get("evidence_id")]),
                                     "sources": c.get("sources", [c.get("actor")])})
    return {"definition": "Confident exported free cell centre strictly inside an actual ground-blocking box XY footprint; no robot-radius inflation.",
            "vertical_overlap_band_m": list(BODY_Z_INTERVAL), "boundary_epsilon_m": eps,
            "ground_blocking_box_count": len(boxes),
            "reference_strict_occupied_center_cells": reference["strict_occupied"],
            "reference_boundary_ambiguous_center_cells": reference["boundary_ambiguous"],
            "observed_strict_occupied_center_cells": observed_occupied_centres,
            "scored_predicted_free_cell_count": scored_free, "false_free_cell_count": false_free,
            "false_free_fraction_of_scored_predicted_free": round(false_free/scored_free, 8) if scored_free else None,
            "false_free_fraction_of_observed_strict_occupied_centres": round(false_free/observed_occupied_centres, 8)
                if observed_occupied_centres else None,
            "excluded_boundary_ambiguous_observed_cells": boundary_observed,
            "excluded_boundary_ambiguous_free_cells": boundary_free,
            "unscored_free_cells_outside_private_bounds": outside_free,
            "excluded_conflicting_free_cells": conflict_free, "examples": examples,
            "limitations": ["Cell centres only: thin/grid-aligned walls can have no strict interior sample; the reference count and excluded boundary count must be reported.",
                            "A free centre does not certify the whole cell or an inflated robot footprint.",
                            "Unknown/unobserved obstacles are not counted as false-free; this is not complete occupied-space recall.",
                            "The z band is an explicit scoring envelope. High door lintels are excluded; this is not full 3D clearance."]}


def sampled_root_clearance(scene, frames):
    """Audit saved active root XY points, not wheel/body contacts or sweeps."""
    boxes = ground_blocking_boxes(scene)
    rows = {}
    eps = BOUNDARY_EPSILON_M
    for actor in ("A", "B", "AB"):
        samples = []
        seen = set()
        for f in frames:
            stamp, r = f.get("time"), f.get("robots", {}).get(actor, {})
            p = r.get("pose", [])
            if (not r.get("active") or not isinstance(stamp, (int, float)) or not math.isfinite(stamp)
                    or not isinstance(p, list) or len(p) < 2
                    or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in p[:2])):
                continue
            key = (stamp, p[0], p[1])
            if key in seen:
                continue
            seen.add(key)
            if not boxes:
                continue
            signed, nearest = min((point_box_signed_clearance(p[0], p[1], b), i) for i, b in enumerate(boxes))
            hit = [b.get("name", "unnamed") for b in boxes if
                   abs(p[0]-b["center"][0]) < b["size"][0]/2-eps
                   and abs(p[1]-b["center"][1]) < b["size"][1]/2-eps]
            samples.append({"time": stamp, "pose_xy": p[:2], "signed_clearance_m": signed,
                            "nearest_box": boxes[nearest].get("name", "unnamed"), "strict_inside_boxes": hit})
        worst = min(samples, key=lambda s: s["signed_clearance_m"]) if samples else None
        inside = [s for s in samples if s["strict_inside_boxes"]]
        rows[actor] = {"active_root_sample_count": len(samples), "root_strict_inside_box_sample_count": len(inside),
                       "minimum_planar_point_to_box_clearance_m": round(max(0., worst["signed_clearance_m"]), 6) if worst else None,
                       "minimum_signed_planar_clearance_m": round(worst["signed_clearance_m"], 6) if worst else None,
                       "minimum_sample": worst, "strict_inside_examples": inside[:30]}
    minima = [r["minimum_signed_planar_clearance_m"] for r in rows.values() if r["minimum_signed_planar_clearance_m"] is not None]
    return {"status": "measured_samples" if minima else "unknown",
            "definition": "Saved active robot root XY versus uninflated ground-blocking physical boxes, deduplicated by actor/time/XY.",
            "vertical_overlap_band_m": list(BODY_Z_INTERVAL), "boundary_epsilon_m": eps,
            "minimum_planar_point_to_box_clearance_m": round(max(0., min(minima)), 6) if minima else None,
            "minimum_signed_planar_clearance_m": min(minima) if minima else None,
            "root_strict_inside_box_sample_count": sum(r["root_strict_inside_box_sample_count"] for r in rows.values()),
            "per_actor": rows,
            "limitations": ["The root is a point: positive clearance does not prove robot body/wheels never contacted a wall.",
                            "Sampled frames do not certify the swept trajectory between saved timestamps.",
                            "Negative signed distance is point penetration depth into an XY box; it is not a PhysX contact/force report.",
                            "No radius-based approximate body intrusion is promoted to a physical collision assertion."]}


def reachable_cells(scene, resolution, radius=.30):
    bounds = scene.get("evaluation", {}).get("bounds_xy")
    if not isinstance(bounds, list) or len(bounds) != 4 or not all(math.isfinite(float(v)) for v in bounds):
        raise ValueError("Offline evaluation needs explicit private bounds_xy")
    xmin, ymin, xmax, ymax = bounds
    if xmin >= xmax or ymin >= ymax:
        raise ValueError("Private bounds must have positive extent")
    obstacles = scene.get("obstacles", [])
    free = set()
    for ix in range(math.floor(xmin / resolution), math.ceil(xmax / resolution)):
        for iy in range(math.floor(ymin / resolution), math.ceil(ymax / resolution)):
            x, y = (ix + .5) * resolution, (iy + .5) * resolution
            if xmin <= x <= xmax and ymin <= y <= ymax and not blocked_xy(obstacles, x, y, radius):
                free.add((ix, iy))
    pose = scene.get("spawn_poses", {}).get("AB", scene["spawn_poses"]["A"])
    start = (math.floor(pose[0] / resolution), math.floor(pose[1] / resolution))
    if start not in free:
        raise ValueError("Private scoring start is not in ground-level free space")
    reached, queue = {start}, deque([start])
    while queue:
        ix, iy = queue.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            other = ix + dx, iy + dy
            if other in free and other not in reached:
                reached.add(other)
                queue.append(other)
    return reached


def evaluate(directory):
    directory = Path(directory).resolve()
    scene_path, map_path = directory / "episode_config.json", directory / "exploration_map.json"
    if not scene_path.exists() or not map_path.exists():
        return {"status": "unknown", "reason": "FINAL_MAP_OR_EPISODE_MISSING", "run": directory.name}
    scene, mapping = read_json(scene_path), read_json(map_path)
    shared = mapping.get("shared", {})
    resolution = shared.get("resolution_m", mapping.get("config", {}).get("resolution"))
    if not isinstance(resolution, (int, float)) or not math.isfinite(resolution) or resolution <= 0:
        raise ValueError("Map resolution is missing or invalid")
    reachable = reachable_cells(scene, resolution)
    observed = {(int(c["ix"]), int(c["iy"])): c for c in shared.get("cells", [])}
    observed_free = {key for key, c in observed.items() if c.get("state") == "free" and not c.get("conflict")}
    mapped = reachable.intersection(observed_free)
    regions = {}
    for identifier, bounds in scene.get("evaluation", {}).get("regions", {}).items():
        xmin, ymin, xmax, ymax = bounds
        required = {k for k in reachable if xmin <= (k[0] + .5) * resolution <= xmax
                    and ymin <= (k[1] + .5) * resolution <= ymax}
        done = required.intersection(observed_free)
        regions[identifier] = {"reachable_sample_cells": len(required), "observed_free_cells": len(done),
                               "coverage": round(len(done) / len(required), 6) if required else None}
    sources = Counter(source for c in observed.values() for source in c.get("sources", [c.get("actor")]) if source)
    local_counts = {a: len(mapping.get("local", {}).get(a, {}).get("cells", [])) for a in ("A", "B")}
    evidence = mapping.get("evidence", {})
    referenced = {identifier for c in observed.values() for identifier in c.get("evidence_ids", [c.get("evidence_id")]) if identifier}
    missing = sorted(referenced - set(evidence))
    metrics_path = directory / "metrics.json"
    metrics = read_json(metrics_path) if metrics_path.exists() else {}
    record_path = directory / "record.json"
    frames = read_json(record_path).get("frames", []) if record_path.exists() else []
    initial = next((f for f in frames if isinstance(f.get("time"), (int, float))), {})
    first_entry = None
    plane = scene.get("evaluation", {}).get("entry_opening", {}).get("plane_x")
    yrange = scene.get("evaluation", {}).get("entry_opening", {}).get("y_range", [-.9, .9])
    if plane is not None:
        for f in frames:
            r = f.get("robots", {}).get("AB", {})
            p = r.get("pose", [])
            if (r.get("active") and len(p) >= 2 and p[0] > plane + .6
                    and yrange[0] + .3 <= p[1] <= yrange[1] - .3):
                first_entry = {"time": f["time"], "mode": f.get("mode"), "root_pose": p}
                break
    return {"schema_version": 2, "run": directory.name,
            "scope": "Offline exported-map coverage, physical-box false-free centres, and sampled root XY clearance against private geometry; not raw-sensor replay, SLAM accuracy, whole-body contact certification, or online completion authorization.",
            "scoring_model": {"resolution_m": resolution, "robot_center_obstacle_padding_m": .30,
                              "vertical_body_envelope_m": [.10, .85], "connectivity": "four-neighbour from deployment"},
            "recorded_outcome": {k: metrics.get(k) for k in ("success", "stop_reason", "sim_seconds", "error")},
            "initial_recorded_mode": initial.get("mode"), "measured_AB_entry": first_entry,
            "reachable_sample_cells": len(reachable), "observed_free_reachable_cells": len(mapped),
            "reachable_free_coverage": round(len(mapped) / len(reachable), 6),
            "regions": regions, "local_map_cell_counts": local_counts,
            "false_free_audit": map_geometry_audit(scene, observed, resolution),
            "sampled_root_clearance": sampled_root_clearance(scene, frames),
            "shared_cell_source_counts": dict(sources), "map_referenced_evidence_count": len(referenced),
            "missing_map_evidence_records": missing,
            "limitations": ["Coverage uses a conservative circular robot-centre scoring grid, not every visible surface; high coverage alone cannot establish map correctness.",
                            "An exhausted frontier or runner success alone does not certify all private rooms mapped.",
                            "Evidence-index presence is provenance consistency, not independent RGB/depth re-detection.",
                            "Private geometry is used only here after execution and must never enter controller inputs."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = evaluate(args.run_dir)
    output = args.output or args.run_dir / "exploration_validation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output.resolve()), "coverage": result.get("reachable_free_coverage"),
                      "regions": result.get("regions"),
                      "false_free_cell_count": result.get("false_free_audit", {}).get("false_free_cell_count"),
                      "minimum_sampled_root_point_clearance_m": result.get("sampled_root_clearance", {}).get("minimum_planar_point_to_box_clearance_m"),
                      "root_strict_inside_box_sample_count": result.get("sampled_root_clearance", {}).get("root_strict_inside_box_sample_count"),
                      "scope": result.get("scope")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
