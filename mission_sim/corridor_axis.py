"""Estimate a corridor axis from cited positive map cells in the body frame.

Walls may lie on the same side of the current heading. Adjacent occupied runs
bound candidate gaps; both rails must agree across at least four sections.
Multiple distinct supported bands remain unknown. No map cells are changed and
an axis candidate grants no navigation or morphology authority.

Work is bounded by section, pair, seed and refinement caps. A cap overflow
returns unknown rather than dropping inconvenient observed cells.
"""
from __future__ import annotations

import math


def _unknown(reason, revision, **details):
    return {"status": "unknown", "reason": reason, "map_revision": revision,
            "candidate_only": True, "execution_authorized": False, **details}


def _fit(pairs, resolution):
    """One common slope, midpoint intercept and constant two-rail gap."""
    if len(pairs) < 4:
        return None
    xs = [p["along"] for p in pairs]
    if max(xs)-min(xs) < .6-1e-9:
        return None
    mx = sum(xs)/len(xs)
    ys = [(p["lower"][1]+p["upper"][1])/2 for p in pairs]
    my = sum(ys)/len(ys)
    denominator = sum((x-mx)**2 for x in xs)
    if denominator <= 1e-12:
        return None
    slope = sum((x-mx)*(y-my) for x, y in zip(xs, ys))/denominator
    intercept = my-slope*mx
    gap = sum(p["gap"] for p in pairs)/len(pairs)
    midpoint_residual = max(abs(y-(slope*x+intercept)) for x, y in zip(xs, ys))
    # Use each facing cell's ACTUAL along coordinate, not the column centre.
    rail_residual = max(abs(point[1]-(slope*point[0]+intercept+sign*gap/2))
                        for p in pairs for sign, point in ((-1, p["lower"]), (1, p["upper"])))
    if (midpoint_residual > resolution+1e-9 or rail_residual > resolution+1e-9
            or abs(math.atan(slope)) > .30+1e-12):
        return None
    return {"slope": slope, "intercept": intercept, "gap": gap,
            "midpoint_residual": midpoint_residual, "rail_residual": rail_residual,
            "lo": min(xs), "hi": max(xs), "pairs": tuple(pairs)}


def _select(model, by_section, resolution):
    selected = []
    for section in sorted(by_section):
        matches = [p for p in by_section[section]
                   if all(abs(point[1]-(model["slope"]*point[0]+model["intercept"]
                                       +sign*model["gap"]/2)) <= resolution+1e-9
                          for sign, point in ((-1, p["lower"]), (1, p["upper"])))]
        # Never break a within-column ambiguity by nearest-to-robot distance.
        if len(matches) > 1:
            return None
        if matches:
            selected.append(matches[0])
    return tuple(selected)


def _signature(pairs):
    return tuple(p["id"] for p in pairs)


def _equivalent(a, b, resolution):
    """Both rails agree within one cell over the UNION of their spans."""
    for x in (min(a["lo"], b["lo"]), max(a["hi"], b["hi"])):
        for sign in (-1, 1):
            ya = a["slope"]*x+a["intercept"]+sign*a["gap"]/2
            yb = b["slope"]*x+b["intercept"]+sign*b["gap"]/2
            if abs(ya-yb) > resolution+1e-9:
                return False
    return True


def estimate_corridor_axis(grid, resolution, pose, *, map_revision=0,
                           max_sections=64, max_pairs=96, max_seeds=4096,
                           max_refinements=4):
    """Pure function over {(ix,iy): row}, returning candidate or UNKNOWN.

    Positive means occupied OR conflict, and a nonempty evidence_id is required.
    The original .5..4.5m forward, |lateral|<1.5m, .8..1.35m gap,
    4-section/.6m-span, .30rad-angle, and r-residual bounds remain explicit.
    Lateral zero is valid. Only adjacent occupied runs can bound a gap.
    Multiple persistent non-equivalent bands are conservatively UNKNOWN.
    """
    if (not isinstance(resolution, (int, float)) or not math.isfinite(resolution)
            or resolution <= 0 or len(pose) != 3 or not all(math.isfinite(v) for v in pose)):
        raise ValueError("finite SE2 pose and positive resolution required")
    if min(max_sections, max_pairs, max_seeds, max_refinements) < 1:
        raise ValueError("positive finite work caps required")
    c, s = math.cos(pose[2]), math.sin(pose[2])
    sections = {}
    for key, row in grid.items():
        if not (row.get("state") == "occupied" or row.get("conflict")) or not row.get("evidence_id"):
            continue
        x, y = (key[0]+.5)*resolution, (key[1]+.5)*resolution
        dx, dy = x-pose[0], y-pose[1]
        along, lateral = c*dx+s*dy, -s*dx+c*dy
        if .5 <= along <= 4.5 and abs(lateral) < 1.5:
            # No |lateral| lower cutoff and no sign/straddling assumption.
            sections.setdefault(round(along/resolution), {})[tuple(key)] = (
                along, lateral, str(row["evidence_id"]), tuple(key))
    if len(sections) > max_sections:
        return _unknown("OBSERVED_AXIS_SECTION_BUDGET_EXCEEDED", map_revision)
    by_section = {}
    for section in sorted(sections):
        points = sections[section]
        remaining = set(points)
        runs = []
        # 8-connectivity uses exact grid adjacency, not a new fitted distance.
        while remaining:
            seed = min(remaining)
            remaining.remove(seed)
            stack, component = [seed], []
            while stack:
                key = stack.pop()
                component.append(points[key])
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        neighbor = (key[0]+dx, key[1]+dy)
                        if neighbor in remaining:
                            remaining.remove(neighbor)
                            stack.append(neighbor)
            runs.append(sorted(component, key=lambda p: (p[1], p[3])))
        runs.sort(key=lambda run: (run[0][1], run[0][3]))
        pairs = []
        for lower_run, upper_run in zip(runs, runs[1:]):
            lower, upper = lower_run[-1], upper_run[0]
            gap = upper[1]-lower[1]
            if .8-1e-9 <= gap <= 1.35+1e-9:
                pairs.append({"id": (section, lower[3], upper[3]), "section": section,
                              "along": (lower[0]+upper[0])/2,
                              "gap": gap, "lower": lower, "upper": upper})
        if pairs:
            by_section[section] = pairs
    all_pairs = tuple(p for k in sorted(by_section) for p in by_section[k])
    if len(all_pairs) > max_pairs:
        return _unknown("OBSERVED_AXIS_PAIR_BUDGET_EXCEEDED", map_revision)
    seeds = [(a, b) for i, a in enumerate(all_pairs) for b in all_pairs[i+1:]
             if b["section"] != a["section"] and abs(b["along"]-a["along"]) >= .6-1e-9]
    if len(seeds) > max_seeds:
        return _unknown("OBSERVED_AXIS_SEED_BUDGET_EXCEEDED", map_revision)
    hypotheses = {}
    for a, b in seeds:
        xa, xb = a["along"], b["along"]
        ya = (a["lower"][1]+a["upper"][1])/2
        yb = (b["lower"][1]+b["upper"][1])/2
        slope = (yb-ya)/(xb-xa)
        if abs(math.atan(slope)) > .30+1e-12:
            continue
        model = {"slope": slope, "intercept": ya-slope*xa, "gap": (a["gap"]+b["gap"])/2}
        previous = None
        for _ in range(max_refinements):
            selected = _select(model, by_section, resolution)
            if selected is None:
                break
            fitted = _fit(selected, resolution)
            if fitted is None:
                break
            signature = _signature(selected)
            if signature == previous:
                hypotheses[signature] = fitted
                break
            previous, model = signature, fitted
    if not hypotheses:
        return _unknown("INSUFFICIENT_UNIQUE_COHERENT_OBSERVED_WALL_PAIRS", map_revision,
                        section_count=len(by_section), facing_pair_count=len(all_pairs))
    models = sorted(hypotheses.values(), key=lambda m: (-len(m["pairs"]), -m["hi"]+m["lo"], _signature(m["pairs"])))
    # Complete-link agreement prevents a chain of near-equivalent hypotheses
    # from merging two truly different persistent bands.
    if any(not _equivalent(a, b, resolution) for i, a in enumerate(models) for b in models[i+1:]):
        return _unknown("AMBIGUOUS_OBSERVED_WALL_PAIRS", map_revision,
                        coherent_hypothesis_count=len(models))
    combined = {}
    for model in models:
        for pair in model["pairs"]:
            old = combined.get(pair["section"])
            if old is not None and old["id"] != pair["id"]:
                return _unknown("AMBIGUOUS_OBSERVED_WALL_PAIRS", map_revision)
            combined[pair["section"]] = pair
    fitted = _fit(tuple(combined[k] for k in sorted(combined)), resolution)
    if fitted is None:
        return _unknown("OBSERVED_WALL_PAIR_UNION_NOT_COHERENT", map_revision)
    intercept = fitted["intercept"]
    yaw_delta = math.atan(fitted["slope"])
    target_yaw = math.atan2(math.sin(pose[2]+yaw_delta), math.cos(pose[2]+yaw_delta))
    return {"status": "candidate", "candidate_only": True, "execution_authorized": False,
            "target_pose": [pose[0]-s*intercept, pose[1]+c*intercept, target_yaw],
            "lateral_offset_m": intercept, "heading_correction_rad": yaw_delta,
            "residual_m": fitted["midpoint_residual"], "rail_residual_m": fitted["rail_residual"],
            "section_count": len(fitted["pairs"]), "span_m": fitted["hi"]-fitted["lo"],
            "first_observed_wall_forward_m": fitted["lo"], "map_revision": map_revision,
            "evidence_ids": sorted({p[side][2] for p in fitted["pairs"] for side in ("lower", "upper")}),
            "facing_pair_count": len(all_pairs), "seed_count": len(seeds),
            "source": "unique_consistent_adjacent_observed_wall_runs_not_scene_geometry"}


