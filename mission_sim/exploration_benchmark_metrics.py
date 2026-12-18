"""Offline/observer-only coverage metrics for split versus combined exploration.

The evaluator may know the surveyed room and static obstacle boxes.  Never give
its ROI, denominator, or scores to the exploration controller: these are hidden
evaluation data, not navigation observations.  Both variants must use the same
ROI, resolution, sensor streams, time origin and budget.

Example::

    roi = ExplorationROI.from_layout(layout, bounds_xy=[0, -4, 10, 4],
                                     resolution_m=exploration_map.resolution)
    metrics = ExplorationBenchmarkMetrics(roi, budget_s=180, start_time_s=0)
    metrics.sample(now, exploration_map, states=runtime.states)
    metrics.write(output_directory)

Accepts ExplorationMap's public shared_grid/grids attributes, export() result,
snapshot(include_cells=True), or a mapping keyed by (ix, iy).  Source overlap is
only available when genuinely separate local grids are supplied; fused sources
lists cannot establish which source observed a cell as free.  A/B are *sensor
identities*, including when both sensors are carried by AB.

The primary coverage is the cumulative union of correctly observed free cells
inside a fixed, centre-rasterized ground-truth free-floor ROI.  Current-map free
coverage is also reported, so later contradictory observations remain visible.
Threshold times are first sampled crossings, without unobserved interpolation.
"""
from __future__ import annotations

from dataclasses import dataclass
import csv
import hashlib
import json
import math
from pathlib import Path
from collections.abc import Mapping


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _rectangle(value, name):
    if len(value) != 4:
        raise ValueError(f"{name} must be [xmin, ymin, xmax, ymax]")
    result = tuple(_finite(v, name) for v in value)
    if result[2] <= result[0] or result[3] <= result[1]:
        raise ValueError(f"{name} must have positive area")
    return result


@dataclass(frozen=True)
class ExplorationROI:
    """Fixed evaluation mask; footprint rectangles use map-frame metres.

    Cell-centre rasterization is explicit, deterministic and body independent.
    It does not inflate obstacles by either body's navigation footprint, which
    would otherwise create different denominators for A/B and AB.
    """

    bounds_xy: tuple
    resolution_m: float
    excluded_rectangles_xy: tuple
    free_cells: frozenset
    fingerprint: str

    @classmethod
    def from_rectangles(cls, bounds_xy, resolution_m, excluded_rectangles_xy=()):
        bounds = _rectangle(bounds_xy, "bounds_xy")
        resolution = _finite(resolution_m, "resolution_m")
        if resolution <= 0:
            raise ValueError("resolution_m must be positive")
        obstacles = tuple(sorted(_rectangle(v, "excluded rectangle") for v in excluded_rectangles_xy))
        xmin, ymin, xmax, ymax = bounds
        cells = set()
        for ix in range(math.floor(xmin / resolution), math.ceil(xmax / resolution)):
            x = (ix + .5) * resolution
            for iy in range(math.floor(ymin / resolution), math.ceil(ymax / resolution)):
                y = (iy + .5) * resolution
                if not (xmin <= x < xmax and ymin <= y < ymax):
                    continue
                if any(a <= x < c and b <= y < d for a, b, c, d in obstacles):
                    continue
                cells.add((ix, iy))
        if not cells:
            raise ValueError("Evaluation ROI has no free cells")
        signature = json.dumps({"bounds": bounds, "resolution": resolution,
                                "excluded_rectangles": obstacles}, sort_keys=True)
        return cls(bounds, resolution, obstacles, frozenset(cells),
                   hashlib.sha256(signature.encode()).hexdigest()[:20])

    @classmethod
    def from_layout(cls, layout, bounds_xy, resolution_m, *, ground_z=0.,
                    obstacle_min_height_m=.12, clearance_height_m=1.):
        """Exclude physical axis-aligned boxes intersecting the floor/body band.

        Uses the actual isaac_scene layout schema: obstacles[].center and size.
        Boxes wholly below the floor or wholly above clearance_height_m do not
        remove floor area.  The same height interval must be used in both arms.
        This adapter is for the flat-room benchmark, not stairs or overhangs.
        """
        ground = _finite(ground_z, "ground_z")
        low = _finite(obstacle_min_height_m, "obstacle_min_height_m")
        high = _finite(clearance_height_m, "clearance_height_m")
        if not 0 <= low < high:
            raise ValueError("Require 0 <= obstacle_min_height_m < clearance_height_m")
        rectangles = []
        for box in layout.get("obstacles", ()):
            center = tuple(_finite(v, "obstacle.center") for v in box["center"])
            size = tuple(_finite(v, "obstacle.size") for v in box["size"])
            if len(center) != 3 or len(size) != 3 or min(size) <= 0:
                raise ValueError("Obstacle center/size must be positive-size 3D boxes")
            if center[2] + size[2] / 2 <= ground + low or center[2] - size[2] / 2 >= ground + high:
                continue
            rectangles.append((center[0] - size[0] / 2, center[1] - size[1] / 2,
                               center[0] + size[0] / 2, center[1] + size[1] / 2))
        return cls.from_rectangles(bounds_xy, resolution_m, rectangles)

    def metadata(self):
        return {"bounds_xy": list(self.bounds_xy), "resolution_m": self.resolution_m,
                "free_floor_cells": len(self.free_cells),
                "free_floor_area_m2": len(self.free_cells) * self.resolution_m ** 2,
                "mask_fingerprint": self.fingerprint,
                "rasterization": "cell_centres; uninflated_physical_obstacle_footprints",
                "excluded_rectangles_xy": [list(v) for v in self.excluded_rectangles_xy],
                "scope": "evaluation_only_not_controller_input"}


def _grid_rows(grid, expected_resolution):
    """Normalize public occupancy schemas without guessing missing observations."""
    if not isinstance(grid, Mapping):
        raise ValueError("Expected a grid mapping or snapshot with cells")
    if "resolution_m" in grid and not math.isclose(float(grid["resolution_m"]), expected_resolution):
        raise ValueError("Observation grid and evaluation mask resolutions differ")
    if "cells" in grid:
        return [((int(row["ix"]), int(row["iy"])), row) for row in grid["cells"]]
    if "observed_cells" in grid:
        raise ValueError("Snapshot lacks cells; call snapshot(include_cells=True)")
    rows = []
    for key, row in grid.items():
        if not isinstance(key, tuple) or len(key) != 2 or not isinstance(row, Mapping):
            raise ValueError("Raw grid must map (ix, iy) to observation records")
        if any(isinstance(v, bool) or not isinstance(v, int) for v in key):
            raise ValueError("Grid cell indices must be integers")
        rows.append((key, row))
    return rows


class ExplorationBenchmarkMetrics:
    """Read-only observer, sampled in simulation time at a fixed cadence.

    sample() accepts full persistent maps, not deltas.  Above-budget samples are
    rejected so future observations cannot improve a fixed-budget result.
    summary() explicitly marks interrupted/short runs instead of treating their
    last coverage as a completed budget result.  Path lengths use active carrier
    XY trajectories; disappearing actors break continuity across reconfiguration.
    """

    def __init__(self, roi, *, budget_s, start_time_s=0., thresholds=(.5, .7, .8)):
        if not isinstance(roi, ExplorationROI):
            raise TypeError("roi must be an ExplorationROI")
        self.roi = roi
        self.budget_s = _finite(budget_s, "budget_s")
        self.start_time_s = _finite(start_time_s, "start_time_s")
        if self.budget_s <= 0:
            raise ValueError("budget_s must be positive")
        self.thresholds = tuple(sorted(set(_finite(v, "threshold") for v in thresholds)))
        if any(not 0 < v <= 1 for v in self.thresholds):
            raise ValueError("Coverage thresholds must lie in (0, 1]")
        self.threshold_times_s = {v: None for v in self.thresholds}
        self.samples = []
        self._ever_free = set()
        self._ever_observed = set()
        self._local_free = {}
        self._last_positions = {}
        self._path_lengths = {}
        self._path_observation_available = False
        self._source_observation_available = False

    def sample(self, time_s, observation_map, *, states=None, local_grids=None):
        elapsed = _finite(time_s, "time_s") - self.start_time_s
        if elapsed < -1e-8 or elapsed > self.budget_s + 1e-8:
            raise ValueError("Sample time is outside the fixed evaluation budget")
        elapsed = max(0., min(self.budget_s, elapsed))
        if self.samples and elapsed <= self.samples[-1]["elapsed_s"]:
            raise ValueError("Sample times must increase strictly")
        if hasattr(observation_map, "shared_grid"):
            if not math.isclose(observation_map.resolution, self.roi.resolution_m):
                raise ValueError("Map and evaluation mask resolutions differ")
            shared = observation_map.shared_grid
            if local_grids is None:
                local_grids = getattr(observation_map, "grids", None)
        elif isinstance(observation_map, Mapping) and "shared" in observation_map:
            shared = observation_map["shared"]
            if local_grids is None:
                local_grids = observation_map.get("local")
        else:
            shared = observation_map
        observed, free = set(), set()
        for key, row in _grid_rows(shared, self.roi.resolution_m):
            if key not in self.roi.free_cells:
                continue
            if row.get("state") in ("free", "occupied"):
                observed.add(key)
            if row.get("state") == "free" and not row.get("conflict", False):
                free.add(key)
        self._ever_observed.update(observed)
        self._ever_free.update(free)
        if local_grids is not None:
            self._source_observation_available = True
            for actor, grid in local_grids.items():
                cells = self._local_free.setdefault(str(actor), set())
                cells.update(key for key, row in _grid_rows(grid, self.roi.resolution_m)
                             if key in self.roi.free_cells and row.get("state") == "free"
                             and not row.get("conflict", False))
        if states is not None:
            self._path_observation_available = True
            current = {}
            for actor, state in states.items():
                if not state.get("active", False) or state.get("pose") is None:
                    continue
                xy = tuple(_finite(v, f"{actor}.pose") for v in state["pose"][:2])
                if len(xy) != 2:
                    raise ValueError("Robot poses must include x and y")
                current[actor] = xy
                self._path_lengths.setdefault(actor, 0.)
                if actor in self._last_positions:
                    self._path_lengths[actor] += math.dist(xy, self._last_positions[actor])
            self._last_positions = current
        else:
            # Missing states cannot be bridged as though a measured path exists.
            self._last_positions = {}
        area = self.roi.resolution_m ** 2
        coverage = len(self._ever_free) / len(self.roi.free_cells)
        for threshold in self.thresholds:
            if self.threshold_times_s[threshold] is None and coverage >= threshold:
                self.threshold_times_s[threshold] = elapsed
        overlap = self._overlap()
        record = {"elapsed_s": elapsed, "coverage": coverage,
                  "cumulative_free_cells": len(self._ever_free),
                  "cumulative_free_area_m2": len(self._ever_free) * area,
                  "current_free_coverage": len(free) / len(self.roi.free_cells),
                  "current_free_area_m2": len(free) * area,
                  "cumulative_observed_roi_area_m2": len(self._ever_observed) * area,
                  "active_carrier_path_total_m": sum(self._path_lengths.values())
                      if self._path_observation_available else None,
                  "path_by_actor_m": dict(self._path_lengths),
                  **overlap}
        self.samples.append(record)
        return record.copy()

    def _overlap(self):
        if not self._source_observation_available:
            return {"sensor_source_overlap_area_m2": None, "sensor_source_overlap_fraction": None,
                    "source_free_area_m2": None}
        counts = {}
        for cells in self._local_free.values():
            for key in cells:
                counts[key] = counts.get(key, 0) + 1
        duplicate_cells = sum(v >= 2 for v in counts.values())
        area = self.roi.resolution_m ** 2
        return {"sensor_source_overlap_area_m2": duplicate_cells * area,
                "sensor_source_overlap_fraction": duplicate_cells / len(counts) if counts else 0.,
                "source_free_area_m2": {actor: len(cells) * area
                                        for actor, cells in sorted(self._local_free.items())}}

    def summary(self):
        last = self.samples[-1] if self.samples else None
        elapsed = last["elapsed_s"] if last else 0.
        complete = bool(last and math.isclose(elapsed, self.budget_s, abs_tol=1e-8, rel_tol=0))
        # Stepwise hold: discovery is credited only after an actual sample.
        auc = sum(a["coverage"] * (b["elapsed_s"] - a["elapsed_s"])
                  for a, b in zip(self.samples, self.samples[1:]))
        return {"schema_version": 1, "roi": self.roi.metadata(),
                "start_time_s": self.start_time_s, "budget_s": self.budget_s,
                "sampled_until_s": elapsed, "budget_complete": complete,
                "coverage_at_budget": last["coverage"] if complete else None,
                "last_observed_coverage": last["coverage"] if last else None,
                "coverage_auc_until_last_sample_s": auc,
                "normalized_coverage_auc_at_budget": auc / self.budget_s if complete else None,
                "threshold_times_s": {f"T{v * 100:g}": self.threshold_times_s[v] for v in self.thresholds},
                "threshold_time_definition": "first_sampled_crossing_from_fixed_start; null_if_not_reached",
                "sample_count": len(self.samples), "last_sample": last.copy() if last else None,
                "path_definition": "sum_of_active_physical_carrier_xy_paths; not_energy_or_module_distance",
                "overlap_definition": "free_cells_observed_by_2plus_sensor_sources / source_union; A/B_are_sensor_ids",
                "coverage_definition": "ever_observed_conflict_free_free_cells / fixed_true_free_floor_cells",
                "scope": "evaluator_only; map_and_pose_inputs_are_read_only"}

    def write(self, output_dir, *, prefix="exploration_benchmark"):
        """Write auditable JSON (all samples) and a flat plotting CSV."""
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        json_path = directory / f"{prefix}.json"
        csv_path = directory / f"{prefix}.csv"
        json_path.write_text(json.dumps({**self.summary(), "samples": self.samples},
                                       indent=2, allow_nan=False) + "\n")
        fields = ["elapsed_s", "coverage", "cumulative_free_cells", "cumulative_free_area_m2",
                  "current_free_coverage", "current_free_area_m2", "cumulative_observed_roi_area_m2",
                  "active_carrier_path_total_m", "sensor_source_overlap_area_m2",
                  "sensor_source_overlap_fraction"]
        with csv_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self.samples)
        return {"json": str(json_path), "csv": str(csv_path)}


def _self_check():
    """Tiny arithmetic checks; no simulator, network or optional dependencies."""
    roi = ExplorationROI.from_rectangles([0, 0, 4, 1], 1, [[3, 0, 4, 1]])
    metrics = ExplorationBenchmarkMetrics(roi, budget_s=2)
    free = {"state": "free"}
    grid = {(0, 0): free, (1, 0): free, (3, 0): free, (9, 0): free}
    local = {"A": {(0, 0): free, (1, 0): free}, "B": {(1, 0): free}}
    row = metrics.sample(0, grid, local_grids=local,
                         states={"AB": {"active": True, "pose": [0, 0, 0]}})
    assert row["coverage"] == 2 / 3  # union, no source double counting or outside cells
    assert row["sensor_source_overlap_fraction"] == .5
    grid[(2, 0)] = free
    metrics.sample(1, grid, states={"AB": {"active": True, "pose": [1, 0, 0]}})
    metrics.sample(2, grid, states={"A": {"active": True, "pose": [10, 0, 0]},
                                   "AB": {"active": False, "pose": [999, 0, 0]}})
    result = metrics.summary()
    assert result["threshold_times_s"] == {"T50": 0., "T70": 1., "T80": 1.}
    assert result["last_sample"]["active_carrier_path_total_m"] == 1.
    assert result["budget_complete"] and result["coverage_at_budget"] == 1.
    assert math.isclose(result["normalized_coverage_auc_at_budget"], 5 / 6)
    incomplete = ExplorationBenchmarkMetrics(roi, budget_s=2)
    incomplete.sample(0, {(0, 0): free})
    assert incomplete.summary()["coverage_at_budget"] is None
    assert incomplete.summary()["threshold_times_s"]["T50"] is None
    print("Exploration metrics self-check passed: union, ROI, thresholds, budget, and topology path discontinuity.")


if __name__ == "__main__":
    _self_check()
