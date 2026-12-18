"""Bounded, sensor-only elevation observations and partial stair hypotheses.

Input points have already been registered into ``map`` and robot-masked by the
onboard depth pipeline. This module does not read scene geometry, ray through
occlusions, estimate localization, clear occupancy or authorize locomotion.
Horizontal patches describe measured surface samples, not load-bearing ground.
Multiple horizontal layers in one XY cell are deliberately ambiguous in 2.5D.
"""
from __future__ import annotations

from collections import defaultdict
import copy
import math

import numpy as np


DEFAULT_CONFIG = {
    "resolution_m": .15, "sample_voxel_m": .02, "height_cluster_gap_m": .035,
    "min_patch_points": 6, "min_patch_span_m": .025,
    "max_patch_slope_degrees": 12., "max_patch_residual_m": .015,
    "vertical_column_m": .03, "min_vertical_span_m": .07,
    "component_height_tolerance_m": .035, "min_component_cells": 2,
    "min_rise_m": .06, "max_rise_m": .45, "max_surface_gap_m": .22,
    "min_stair_risers": 3, "max_stair_risers": 16,
    "min_tread_depth_m": .10, "max_tread_depth_m": .65,
    "rise_consistency_m": .025, "pitch_consistency_m": .04,
    "max_cells": 4096, "max_points_per_cell": 48, "max_points": 24000,
    "max_cell_evidence": 6, "max_components": 256,
    "max_candidates": 24, "evidence_ttl": 15.,
}


def _id(key):
    return f"elevation:{key[0]}:{key[1]}"


def _metadata(record):
    """No private image paths, arbitrary adapter fields or scene labels."""
    actor = record.get("source_actor", record.get("actor"))
    timestamp = record.get("time")
    epoch = record.get("epoch", 0)
    if (not isinstance(record.get("id"), str) or not record["id"]
            or not isinstance(actor, str) or not actor
            or not isinstance(record.get("carrier", actor), str) or not record.get("carrier", actor)
            or record.get("frame") != "map"
            or isinstance(timestamp, bool) or not isinstance(timestamp, (int, float))
            or not math.isfinite(timestamp) or timestamp < 0
            or isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0):
        raise ValueError("Elevation evidence requires id/actor/carrier/epoch and finite map acquisition time")
    return {"id": record["id"], "source_actor": actor,
            "carrier": record.get("carrier", actor), "epoch": epoch,
            "time": float(timestamp), "frame": "map"}


def _plane(points, cfg):
    if len(points) < cfg["min_patch_points"]:
        return None
    center = points.mean(axis=0)
    xy = points[:, :2]-center[:2]
    if (np.linalg.matrix_rank(xy, tol=1e-7) < 2
            or np.min(np.ptp(xy, axis=0)) < cfg["min_patch_span_m"]):
        return None
    design = np.column_stack((xy, np.ones(len(points))))
    coef, _, _, _ = np.linalg.lstsq(design, points[:, 2], rcond=None)
    residual = float(np.quantile(np.abs(points[:, 2]-design@coef), .95))
    slope = math.degrees(math.atan(math.hypot(*coef[:2])))
    if slope > cfg["max_patch_slope_degrees"] or residual > cfg["max_patch_residual_m"]:
        return None
    normal = np.array([-coef[0], -coef[1], 1.]); normal /= np.linalg.norm(normal)
    return {"height_at_centroid_m": float(coef[2]), "centroid_map_m": center.tolist(),
            "normal": normal.tolist(), "slope_degrees": slope,
            "fit_residual_p95_m": residual,
            "spread_p95_m": float(np.quantile(np.abs(points[:, 2]-np.median(points[:, 2])), .95)),
            "visible_bounds_xy_m": [*points[:, :2].min(axis=0).tolist(), *points[:, :2].max(axis=0).tolist()],
            "sample_count": len(points)}


def _height_at(patch, xy):
    normal = patch["normal"]
    center = patch["centroid_map_m"]
    return patch["height_at_centroid_m"]-sum(normal[i]*(xy[i]-center[i]) for i in (0, 1))/normal[2]


def _component_height(component, xy):
    """Reduce local edge-fit contamination without assuming a zero floor."""
    values = np.array([_height_at(patch, xy) for patch in component["patches"]])
    return float(np.median(values)), float(np.quantile(np.abs(values-np.median(values)), .95))


def _query_time(state, now):
    timestamp = state["time"] if now is None else float(now)
    if not math.isfinite(timestamp) or timestamp < state["time"]-1e-9:
        raise ValueError("Query time precedes the requested immutable elevation snapshot")
    return timestamp


def project_cell(state, identifier, now=None):
    timestamp = _query_time(state, now)
    row = state["cells"].get(identifier)
    if row is None:
        return {"id": identifier, "status": "unknown", "reason": "NO_MEASURED_ELEVATION_RETURNS",
                "observed_height_m": None, "traversability": "unknown", "execution_authorized": False}
    result = copy.deepcopy(row)
    result.update(age_seconds=max(0., timestamp-row["time"]),
                  stale=timestamp-row["oldest_sample_time"] > state["evidence_ttl"])
    for layer in result["layers"]:
        layer["stale"] = timestamp-layer["oldest_sample_time"] > state["evidence_ttl"]
    positive = result.get("positive_vertical_observation")
    if positive:
        positive["stale"] = timestamp-positive["time"] > state["evidence_ttl"]
    return result


def project_summary(state, now=None):
    timestamp = _query_time(state, now)
    cells = state["cells"].values()
    return {"schema_version": 1, "frame": "map", "time": timestamp,
            "resolution_m": state["resolution_m"], "observed_cells": len(state["cells"]),
            "horizontal_patch_cells": sum(bool(c["layers"]) for c in cells),
            "ambiguous_multilayer_cells": sum(c["multilayer_ambiguity"] for c in cells),
            "vertical_boundary_cells": sum(c["positive_vertical_observation"] is not None for c in cells),
            "stale_cells": sum(timestamp-c["oldest_sample_time"] > state["evidence_ttl"] for c in cells),
            "horizontal_components": len(state["components"]),
            "stair_candidates": sum(c["kind"] in ("observed_stair_sequence_candidate", "partial_stair_sequence_candidate")
                                    for c in state["candidates"].values()),
            "candidate_ids": list(state["candidates"]),
            "unknown_outside_observed_cells": True, "evicted_cells_total": state["evicted_cells_total"],
            "source": "filtered_registered_onboard_map_points",
            "height_reference": "measured_map_z; no_global_flat_ground_substitution",
            "representation": "partial_2.5D_observed_surfaces_with_explicit_multilayer_ambiguity",
            "query_id_format": "elevation:ix:iy", "dense_cells_sent_to_agent": False,
            "traversability": "unknown", "execution_authorized": False,
            "limitations": ["No-return, occlusion and evicted cells remain unknown",
                "Horizontal surface samples do not establish whole-footprint or load-bearing support",
                "Multiple layers and overhangs require a fuller 3D representation",
                "Geometric stair candidates are not semantic identification or permission to climb",
                "Aligned calibrated map poses are assumed; no localization or cross-robot alignment is estimated",
                "Dispersion measures omit uncalibrated localization and sensor systematic error"]}


class ObservedElevationMap:
    """Local sensor processing with bounded samples, cells and hypotheses.

    Published rows are replaced rather than mutated. ``freeze`` retains a shallow
    dictionary of immutable published rows, so world revisions do not copy dense
    point samples. A newer floor return never erases a positive vertical band.
    """

    def __init__(self, config=None):
        supplied = dict(config or {})
        if set(supplied)-set(DEFAULT_CONFIG):
            raise ValueError("Unknown elevation configuration field")
        self.config = {**DEFAULT_CONFIG, **supplied}
        integers = {"min_patch_points", "min_component_cells", "min_stair_risers", "max_stair_risers",
                    "max_cells", "max_points_per_cell", "max_points", "max_cell_evidence",
                    "max_components", "max_candidates"}
        for key, value in self.config.items():
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value <= 0
                    or (key in integers and not isinstance(value, int))):
                raise ValueError(f"Invalid elevation configuration {key}")
        if (self.config["min_patch_points"] < 3
                or self.config["max_points_per_cell"] < self.config["min_patch_points"]
                or self.config["max_rise_m"] <= self.config["min_rise_m"]
                or self.config["max_tread_depth_m"] <= self.config["min_tread_depth_m"]
                or self.config["min_stair_risers"] < 2
                or self.config["max_stair_risers"] < self.config["min_stair_risers"]
                or self.config["max_patch_slope_degrees"] >= 90):
            raise ValueError("Inconsistent elevation limits")
        self.now = 0.
        self.cells = {}
        self.components = {}
        self.candidates = {}
        self._samples = {}
        self.evicted_cells_total = 0

    def ingest_batch(self, observations, *, now=None):
        prepared = []
        seen = set()
        for record, points in observations:
            meta = _metadata(record)
            if meta["id"] in seen:
                raise ValueError("Duplicate elevation evidence in one batch")
            seen.add(meta["id"])
            points = np.asarray(points, dtype=np.float64)
            if not points.size:
                points = np.empty((0, 3))
            if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
                raise ValueError("Elevation points must be finite measured Nx3 map coordinates")
            prepared.append((meta, points))
        timestamp = max([self.now]+[m["time"] for m, _ in prepared]) if now is None else float(now)
        if (not math.isfinite(timestamp) or timestamp < self.now-1e-9
                or any(m["time"] > timestamp+1e-9 for m, _ in prepared)):
            raise ValueError("Elevation publication time cannot precede acquisition or current state")
        # Validation above is atomic: invalid later frames cannot partly publish.
        touched = set()
        resolution = self.config["resolution_m"]
        voxel = self.config["sample_voxel_m"]
        for meta, points in prepared:
            for point in points:
                key = tuple(int(v) for v in np.floor(point[:2]/resolution))
                sample_key = tuple(int(v) for v in np.floor(point/voxel))
                samples = self._samples.setdefault(key, {})
                old = samples.get(sample_key)
                if old is None or meta["time"] > old[1]["time"] or (
                        meta["time"] == old[1]["time"] and meta["id"] > old[1]["id"]):
                    samples[sample_key] = (point.tolist(), meta)
                    touched.add(key)
        self.now = timestamp
        for key in touched:
            samples = self._samples[key]
            if len(samples) > self.config["max_points_per_cell"]:
                # Time first; deterministic spatial spread among equally new samples.
                ordered = sorted(samples.items(), key=lambda x: (-x[1][1]["time"], x[0]))
                times = sorted({row[1][1]["time"] for row in ordered}, reverse=True)
                selected = []
                limit = self.config["max_points_per_cell"]
                for time in times:
                    group = [row for row in ordered if row[1][1]["time"] == time]
                    remaining = limit-len(selected)
                    if len(group) > remaining:
                        group = [group[int(i)] for i in np.linspace(0, len(group)-1, remaining)]
                    selected.extend(group)
                    if len(selected) == limit:
                        break
                self._samples[key] = dict(selected)
            self.cells[_id(key)] = self._derive_cell(key)
        self._evict()
        if touched:
            self._derive_components_and_candidates()

    def _evict(self):
        total = sum(len(v) for v in self._samples.values())
        if len(self.cells) <= self.config["max_cells"] and total <= self.config["max_points"]:
            return
        for identifier, row in sorted(self.cells.items(), key=lambda item: (item[1]["time"], item[0])):
            key = tuple(row["cell"])
            total -= len(self._samples.pop(key, {}))
            del self.cells[identifier]
            self.evicted_cells_total += 1
            if len(self.cells) <= self.config["max_cells"] and total <= self.config["max_points"]:
                break

    def _derive_cell(self, key):
        samples = list(self._samples[key].values())
        points = np.array([row[0] for row in samples])
        source_rows = {row[1]["id"]: row[1] for row in samples}
        refs = sorted(source_rows.values(), key=lambda row: (row["time"], row["id"]))[-self.config["max_cell_evidence"]:]
        # A densely sampled riser can connect every z value between two treads.
        # Seed narrow height bands, fit their actual 2D samples, then merge only
        # compatible planes. Vertical-line bands fail the XY-rank requirement.
        bands = defaultdict(list)
        for i, point in enumerate(points):
            bands[round(float(point[2])/.02)].append(i)
        clusters = []
        for indices in bands.values():
            seed = float(np.median(points[indices, 2]))
            selected = np.flatnonzero(np.abs(points[:, 2]-seed) <= self.config["max_patch_residual_m"])
            # For a dominant nearly level tread, nearby riser returns should
            # not tilt its least-squares estimate. This data-driven mode test
            # applies at any map z; ramps without a dominant band keep their
            # full sloped fit. It is not a global flat-floor prior.
            if len(selected):
                quantized = np.round(points[selected, 2]/.003)
                levels, counts = np.unique(quantized, return_counts=True)
                mode = levels[int(np.argmax(counts))]
                center = float(np.median(points[selected[quantized == mode], 2]))
                tight = selected[np.abs(points[selected, 2]-center) <= .003]
                if len(tight) >= .55*len(selected) and _plane(points[tight], self.config) is not None:
                    selected = tight
            patch = _plane(points[selected], self.config)
            if patch is None:
                continue
            match = None
            for index, old in enumerate(clusters):
                old_patch = _plane(points[old], self.config)
                if (abs(_height_at(patch, points[:, :2].mean(axis=0))
                        -_height_at(old_patch, points[:, :2].mean(axis=0))) < self.config["height_cluster_gap_m"]
                        and np.dot(patch["normal"], old_patch["normal"]) > .98):
                    merged = np.unique(np.concatenate((old, selected)))
                    if _plane(points[merged], self.config) is not None:
                        match = index; selected = merged; break
            if match is None:
                clusters.append(selected)
            else:
                clusters[match] = selected
        layers = []
        for cluster in clusters:
            patch = _plane(points[cluster], self.config)
            if patch:
                ids = {samples[int(i)][1]["id"] for i in cluster}
                used = [source_rows[eid] for eid in ids]
                patch.update(time=max(r["time"] for r in used), oldest_sample_time=min(r["time"] for r in used),
                             evidence_ids=sorted(ids)[-self.config["max_cell_evidence"]:],
                             meaning="visible_horizontal_samples_not_walkable_or_load_bearing_support")
                layers.append(patch)
        columns = defaultdict(list)
        for i, point in enumerate(points):
            columns[tuple(np.floor(point[:2]/self.config["vertical_column_m"]).astype(int))].append(i)
        vertical = [i for indices in columns.values()
                    if len({round(float(points[i, 2])/.025) for i in indices}) >= 4
                    and np.ptp(points[indices, 2]) >= self.config["min_vertical_span_m"] for i in indices]
        old_positive = self.cells.get(_id(key), {}).get("positive_vertical_observation")
        positive = copy.deepcopy(old_positive)
        if vertical:
            records = [samples[i][1] for i in vertical]
            newest = max(records, key=lambda row: (row["time"], row["id"]))
            if positive is None or newest["time"] >= positive["time"]:
                vpoints = points[vertical]
                centered = vpoints-vpoints.mean(axis=0)
                values, vectors = np.linalg.eigh(centered.T@centered/len(vpoints))
                normal = vectors[:, 0]
                residual = float(np.quantile(np.abs(centered@normal), .95))
                horizontal_normal = (normal[:2]/np.linalg.norm(normal[:2])).tolist() if (
                    abs(normal[2]) < .3 and np.linalg.norm(normal[:2]) > .5
                    and residual <= self.config["max_patch_residual_m"]) else None
                positive = {"kind": "positive_vertical_return_band", "time": newest["time"],
                    "visible_z_range_m": [float(vpoints[:, 2].min()), float(vpoints[:, 2].max())],
                    "centroid_map_m": vpoints.mean(axis=0).tolist(),
                    "horizontal_normal_xy": horizontal_normal,
                    "fit_residual_p95_m": residual,
                    "evidence_ids": sorted({r["id"] for r in records})[-self.config["max_cell_evidence"]:],
                    "source_observations": sorted({r["id"]: r for r in records}.values(), key=lambda r: (r["time"], r["id"]))[-self.config["max_cell_evidence"]:],
                    "clearing_policy": "positive_geometry_latched; later_horizontal_samples_do_not_clear_it"}
        ambiguous = len(layers) > 1
        status = ("ambiguous_multiple_horizontal_layers" if ambiguous else "observed_horizontal_patch"
                  if layers else "observed_vertical_boundary" if positive else "unclassified_visible_returns")
        r = self.config["resolution_m"]
        return {"id": _id(key), "cell": list(key), "frame": "map", "resolution_m": r,
                "xy_bounds_m": [key[0]*r, key[1]*r, (key[0]+1)*r, (key[1]+1)*r],
                "status": status, "layers": layers, "observed_height_m": layers[0]["height_at_centroid_m"] if len(layers) == 1 else None,
                "multilayer_ambiguity": ambiguous, "positive_vertical_observation": positive,
                "sample_count": len(samples), "time": max(row[1]["time"] for row in samples),
                "oldest_sample_time": min(row[1]["time"] for row in samples),
                "evidence_ids": [row["id"] for row in refs], "source_observations": copy.deepcopy(refs),
                "no_return_or_unseen_space": "unknown", "complete_surface_extent": "unknown",
                "load_bearing": "unknown", "traversability": "unknown", "execution_authorized": False}

    def _derive_components_and_candidates(self):
        valid = {tuple(row["cell"]): row for row in self.cells.values()
                 if len(row["layers"]) == 1 and not row["multilayer_ambiguity"]}
        remaining = set(valid)
        components = []
        while remaining:
            seed = min(remaining); remaining.remove(seed)
            keys = [seed]; todo = [seed]
            while todo:
                key = todo.pop()
                # Diagonal observed cells can describe the same oblique tread.
                # This groups coplanar samples; it does not fill intervening
                # unknown cells or certify navigation support at a corner.
                for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1),
                               (-1, -1), (-1, 1), (1, -1), (1, 1)):
                    other = key[0]+dx, key[1]+dy
                    if other not in remaining:
                        continue
                    a, b = valid[key]["layers"][0], valid[other]["layers"][0]
                    anchor = (np.array(a["centroid_map_m"][:2])+np.array(b["centroid_map_m"][:2]))/2
                    if abs(_height_at(a, anchor)-_height_at(b, anchor)) <= self.config["component_height_tolerance_m"]:
                        remaining.remove(other); todo.append(other); keys.append(other)
            if len(keys) < self.config["min_component_cells"]:
                continue
            rows = [valid[key] for key in keys]
            patches = [row["layers"][0] for row in rows]
            bounds = np.array([patch["visible_bounds_xy_m"] for patch in patches])
            components.append({"id": f"elevation_surface:{min(keys)[0]}:{min(keys)[1]}",
                "keys": keys, "patches": patches,
                "bounds": [*bounds[:, :2].min(axis=0).tolist(), *bounds[:, 2:].max(axis=0).tolist()],
                "time": max(row["time"] for row in rows), "oldest_sample_time": min(row["oldest_sample_time"] for row in rows),
                "evidence_ids": sorted({eid for row in rows for eid in row["evidence_ids"]})[-6:],
                "source_observations": sorted({meta["id"]: meta for row in rows for meta in row["source_observations"]}.values(),
                                              key=lambda meta: (meta["time"], meta["id"]))[-12:]})
        components.sort(key=lambda row: (-row["time"], row["id"]))
        components = components[:self.config["max_components"]]
        self.components = {row["id"]: row for row in components}
        membership = {key: i for i, row in enumerate(components) for key in row["keys"]}
        pairs = defaultdict(list)
        radius = max(1, math.ceil(self.config["max_surface_gap_m"]/self.config["resolution_m"]))
        for key, index in membership.items():
            for dx in range(-radius, radius+1):
                for dy in range(-radius, radius+1):
                    other = key[0]+dx, key[1]+dy
                    j = membership.get(other)
                    if j is not None and index < j:
                        pairs[index, j].append((key, other))
        transitions = []
        for (i, j), matches in sorted(pairs.items()):
            a, b = components[i], components[j]
            distance = min(math.dist(pair[0], pair[1]) for pair in matches)
            closest = [pair for pair in matches if math.dist(pair[0], pair[1]) <= distance+1e-8]
            best = closest[0]
            pa, pb = valid[best[0]]["layers"][0], valid[best[1]]["layers"][0]
            ca = np.mean([valid[pair[0]]["layers"][0]["centroid_map_m"][:2] for pair in closest], axis=0)
            cb = np.mean([valid[pair[1]]["layers"][0]["centroid_map_m"][:2] for pair in closest], axis=0)
            anchor = (ca+cb)/2
            ah, _ = _component_height(a, anchor)
            bh, _ = _component_height(b, anchor)
            if not self.config["min_rise_m"] <= abs(bh-ah) <= self.config["max_rise_m"]:
                continue
            lower, upper, lp, up = (a, b, pa, pb) if ah < bh else (b, a, pb, pa)
            delta = cb-ca if ah < bh else ca-cb
            axis = delta/np.linalg.norm(delta)
            # A floor or landing is broad in both directions. Prefer the more
            # elongated observed tread's boundary normal, on either side.
            normals = []
            for component in (lower, upper):
                centers = np.array([p["centroid_map_m"][:2] for p in component["patches"]])
                if len(centers) >= 3:
                    values, vectors = np.linalg.eigh(np.cov(centers.T))
                    if values[-1] > max(1e-9, 2*values[0]):
                        normal = vectors[:, 0]
                        if abs(float(normal@axis)) > .7:
                            normals.append((float(values[-1]/max(values[0], 1e-9)), normal))
            if normals:
                normal = max(normals, key=lambda row: row[0])[1]
                axis = normal if normal@axis > 0 else -normal
            tangent = np.array([-axis[1], axis[0]])
            def extent(component, direction):
                lo = []; hi = []
                for patch in component["patches"]:
                    x0, y0, x1, y1 = patch["visible_bounds_xy_m"]
                    projections = np.array([[x0,y0],[x0,y1],[x1,y0],[x1,y1]])@direction
                    lo.append(float(projections.min())); hi.append(float(projections.max()))
                return min(lo), max(hi)
            ld, ud = extent(lower, axis), extent(upper, axis)
            gap = max(ud[0]-ld[1], 0.)
            if gap > self.config["max_surface_gap_m"]:
                continue
            lw, uw = extent(lower, tangent), extent(upper, tangent)
            width = max(0., min(lw[1], uw[1])-max(lw[0], uw[0]))
            if width < self.config["min_patch_span_m"]:
                continue
            # Report a boundary-line center, not the arbitrarily first closest
            # cell at one side of a wide tread. No support is added between it
            # and any sampled surface; this is only a geometry anchor.
            anchor = axis*((ld[1]+ud[0])/2)+tangent*((max(lw[0], uw[0])+min(lw[1], uw[1]))/2)
            z0, lower_dispersion = _component_height(lower, anchor)
            z1, upper_dispersion = _component_height(upper, anchor)
            rise = z1-z0
            if not self.config["min_rise_m"] <= rise <= self.config["max_rise_m"]:
                continue
            verticals = []
            for row in self.cells.values():
                band = row["positive_vertical_observation"]
                if band is None or band.get("horizontal_normal_xy") is None:
                    continue
                delta = np.array(band["centroid_map_m"][:2])-anchor
                if (abs(float(delta@axis)) > max(.16, gap/2+.10)
                        or abs(float(delta@tangent)) > width/2+.15
                        or abs(float(np.dot(band["horizontal_normal_xy"], axis))) < .65
                        or band["visible_z_range_m"][0] > z0+.04
                        or band["visible_z_range_m"][1] < z1-.04
                        or band["visible_z_range_m"][1]-band["visible_z_range_m"][0] > rise+.12):
                    continue
                verticals.append(row)
            if verticals:
                normals = [np.array(row["positive_vertical_observation"]["horizontal_normal_xy"]) for row in verticals]
                normals = [normal if normal@axis > 0 else -normal for normal in normals]
                normal = np.median(normals, axis=0)
                if np.linalg.norm(normal) > .5:
                    axis = normal/np.linalg.norm(normal)
                    tangent = np.array([-axis[1], axis[0]])
                    ld, ud = extent(lower, axis), extent(upper, axis)
                    lw, uw = extent(lower, tangent), extent(upper, tangent)
                    width = max(0., min(lw[1], uw[1])-max(lw[0], uw[0]))
                    anchor = axis*((ld[1]+ud[0])/2)+tangent*((max(lw[0], uw[0])+min(lw[1], uw[1]))/2)
                coordinate = float(np.median([np.dot(row["positive_vertical_observation"]["centroid_map_m"][:2], axis)
                                               for row in verticals]))
                anchor = anchor+axis*(coordinate-float(anchor@axis))
                z0, lower_dispersion = _component_height(lower, anchor)
                z1, upper_dispersion = _component_height(upper, anchor)
                rise = z1-z0
            if (not self.config["min_rise_m"] <= rise <= self.config["max_rise_m"]
                    or width < self.config["min_patch_span_m"]):
                continue
            ids = set(lower["evidence_ids"]+upper["evidence_ids"])
            source_observations = {meta["id"]: meta for meta in lower["source_observations"]+upper["source_observations"]}
            for row in verticals:
                ids.update(row["positive_vertical_observation"]["evidence_ids"])
                source_observations.update({meta["id"]: meta for meta in row["positive_vertical_observation"]["source_observations"]})
            transitions.append({"id": f"elevation_transition:{lower['id']}:{upper['id']}",
                "kind": "observed_height_transition_candidate", "xy": anchor.tolist(),
                "lower_surface_id": lower["id"], "upper_surface_id": upper["id"],
                "step_height_m": rise, "lower_height_at_anchor_m": z0, "upper_height_at_anchor_m": z1,
                "height_dispersion_m": lower_dispersion+upper_dispersion+lp["fit_residual_p95_m"]+up["fit_residual_p95_m"],
                "height_measurement": "median_of_observed_component_planes_at_common_anchor",
                "boundary_anchor_source": "measured_vertical_plane_band" if verticals else "visible_horizontal_patch_envelopes",
                "ascent_axis_xy": axis.tolist(), "visible_width_span_m": width,
                "width_measurement_scope": "overlap_of_visible_patch_envelopes_not_verified_continuous_support",
                "upper_observed_depth_m": ud[1]-ud[0], "horizontal_gap_m": gap,
                "edge_status": "observed_vertical_connection_partial" if verticals else "unknown",
                "edge_width_m": None, "landing_visibility": "observed_partial",
                "landing_visible_bounds_xy_m": upper["bounds"], "landing_complete_extent": "unknown",
                "landing_support": "unknown", "approach_clearance": "unknown", "load_bearing": "unknown",
                "traversability": "unknown", "required_configuration": "unknown", "execution_authorized": False,
                "time": max(lower["time"], upper["time"]),
                "oldest_sample_time": min(lower["oldest_sample_time"], upper["oldest_sample_time"]),
                "evidence_ids": sorted(ids)[-12:],
                "source_observations": [source_observations[eid] for eid in sorted(ids)[-12:] if eid in source_observations],
                "confidence": {"calibrated": False, "basis": "local_plane_fits_and_geometric_consistency"},
                "missing_fields": ["whole_footprint_support", "load_bearing", "approach_clearance", "conditional_skill_support"]
                    + ([] if verticals else ["vertical_edge_connection"])})
        transitions.sort(key=lambda row: (-row["time"], row["id"]))
        transitions = transitions[:self.config["max_candidates"]]
        stairs = self._stair_sequences(transitions)
        self.candidates = {row["id"]: row for row in (stairs+transitions)[:self.config["max_candidates"]]}

    def _stair_sequences(self, transitions):
        sequences = []
        for first in transitions:
            chain = [first]
            while len(chain) < self.config["max_stair_risers"]:
                previous = chain[-1]
                options = []
                for row in transitions:
                    if any(row["id"] == old["id"] for old in chain):
                        continue
                    same_surface = row["lower_surface_id"] == previous["upper_surface_id"]
                    if not same_surface and abs(row["lower_height_at_anchor_m"]-previous["upper_height_at_anchor_m"]) > self.config["component_height_tolerance_m"]:
                        continue
                    if np.dot(first["ascent_axis_xy"], row["ascent_axis_xy"]) < math.cos(math.radians(20)):
                        continue
                    if abs(row["step_height_m"]-first["step_height_m"]) > self.config["rise_consistency_m"]:
                        continue
                    delta = np.array(row["xy"])-np.array(previous["xy"])
                    pitch = float(delta@np.array(first["ascent_axis_xy"]))
                    sideways = abs(float(delta@np.array([-first["ascent_axis_xy"][1], first["ascent_axis_xy"][0]])))
                    lateral_overlap_limit = (previous["visible_width_span_m"]
                                             + row["visible_width_span_m"])/2
                    if not same_surface:
                        # Distinct measured coplanar fragments can support a
                        # partial repeated-height hypothesis, while continuity
                        # and a common full-width cross-section stay unknown.
                        lateral_overlap_limit = 2*max(previous["visible_width_span_m"], row["visible_width_span_m"])
                    if (not self.config["min_tread_depth_m"] <= pitch <= self.config["max_tread_depth_m"]
                            or sideways > lateral_overlap_limit+self.config["resolution_m"]):
                        continue
                    if len(chain) > 1:
                        last = np.array(previous["xy"])-np.array(chain[-2]["xy"])
                        if abs(pitch-float(last@first["ascent_axis_xy"])) > self.config["pitch_consistency_m"]:
                            continue
                    options.append((not same_surface, abs(row["step_height_m"]-first["step_height_m"]), row["id"], row))
                if not options:
                    break
                chain.append(min(options, key=lambda item: item[:3])[3])
            if len(chain) >= self.config["min_stair_risers"]:
                sequences.append(chain)
        sequences.sort(key=lambda chain: (-len(chain), chain[0]["id"]))
        accepted = []; covered = set()
        for chain in sequences:
            ids = {row["id"] for row in chain}
            if ids <= covered:
                continue
            covered.update(ids)
            first, last = chain[0], chain[-1]
            pitches = [float((np.array(b["xy"])-np.array(a["xy"]))@first["ascent_axis_xy"]) for a, b in zip(chain, chain[1:])]
            pitch = float(np.median(pitches))
            final_platform = last["upper_observed_depth_m"] >= 1.7*pitch
            rise = float(np.median([row["step_height_m"] for row in chain]))
            partial = any(a["upper_surface_id"] != b["lower_surface_id"] for a, b in zip(chain, chain[1:]))
            accepted.append({"id": f"elevation_stairs:{first['lower_surface_id']}:{last['upper_surface_id']}",
                "kind": "partial_stair_sequence_candidate" if partial else "observed_stair_sequence_candidate", "xy": first["xy"],
                "ascent_axis_xy": first["ascent_axis_xy"], "observed_risers": len(chain),
                "total_risers": None, "step_height_m": rise, "riser_height_m": rise,
                "riser_heights_m": [row["step_height_m"] for row in chain],
                "riser_height_spread_m": float(np.ptp([row["step_height_m"] for row in chain])),
                "tread_depth_m": pitch, "tread_depths_m": pitches,
                "tread_depth_measurement": "pitch_between_successive_observed_height_boundaries",
                "visible_width_span_m": min(row["visible_width_span_m"] for row in chain),
                "common_observed_width_m": None if partial else min(row["visible_width_span_m"] for row in chain),
                "surface_continuity": "coplanar_fragment_association_unverified" if partial else "observed_patch_component_connections",
                "width_measurement_scope": "visible_patch_envelopes; continuous_full_width_support_unknown",
                "observed_total_rise_m": last["upper_height_at_anchor_m"]-first["lower_height_at_anchor_m"],
                "summed_local_rises_m": sum(row["step_height_m"] for row in chain),
                "rise_closure_error_m": (last["upper_height_at_anchor_m"]-first["lower_height_at_anchor_m"]
                                          -sum(row["step_height_m"] for row in chain)),
                "height_dispersion_m": max(row["height_dispersion_m"] for row in chain),
                "tread_pitch_spread_m": float(np.ptp(pitches)),
                "lower_height_at_anchor_m": first["lower_height_at_anchor_m"],
                "upper_height_at_anchor_m": last["upper_height_at_anchor_m"],
                "transition_ids": [row["id"] for row in chain],
                "edge_status": "all_risers_observed_partial" if all(row["edge_status"] != "unknown" for row in chain) else "some_risers_unobserved",
                "landing_visibility": "observed_horizontal_extent_candidate" if final_platform else "unknown_beyond_visible_treads",
                "landing_visible_depth_m": last["upper_observed_depth_m"] if final_platform else None,
                "landing_visible_bounds_xy_m": last["landing_visible_bounds_xy_m"],
                "landing_complete_extent": "unknown", "landing_support": "unknown", "load_bearing": "unknown",
                "traversability": "unknown", "required_configuration": "unknown", "execution_authorized": False,
                "time": max(row["time"] for row in chain),
                "oldest_sample_time": min(row["oldest_sample_time"] for row in chain),
                "evidence_ids": sorted({eid for row in chain for eid in row["evidence_ids"]})[-12:],
                "source_observations": list({meta["id"]: meta for row in chain for meta in row["source_observations"]}.values())[-12:],
                "confidence": {"calibrated": False, "observed_repetitions": len(chain),
                    "basis": "regular_rises_and_boundary_pitch_with_partial_coplanar_fragment_association" if partial else "connected_horizontal_patches_with_regular_rises_and_boundary_pitch"},
                "missing_fields": ["complete_stair_extent", "whole_footprint_support", "load_bearing",
                    "approach_clearance", "conditional_skill_support"]
                    + ([] if final_platform else ["upper_landing"])
                    + (["same_tread_fragment_continuity", "common_cross_section"] if partial else [])
                    + ([] if all(row["edge_status"] != "unknown" for row in chain) else ["occluded_riser_geometry"])})
        return accepted

    def freeze(self):
        """Immutable-by-convention state; dense samples are deliberately absent."""
        return {"time": self.now, "resolution_m": self.config["resolution_m"],
                "evidence_ttl": self.config["evidence_ttl"], "cells": dict(self.cells),
                "components": dict(self.components), "candidates": dict(self.candidates),
                "evicted_cells_total": self.evicted_cells_total}

    def summary(self, now=None):
        return project_summary(self.freeze(), now)

    def query_cell(self, identifier, now=None):
        return project_cell(self.freeze(), identifier, now)

    def export(self):
        state = self.freeze()
        return {**project_summary(state), "cells": {key: project_cell(state, key) for key in state["cells"]},
                "candidates": copy.deepcopy(state["candidates"]), "limits": copy.deepcopy(self.config),
                "retained_point_samples": sum(len(rows) for rows in self._samples.values())}
