"""Finite visual inspection from actual RGB pixels, with explicit unknowns.

The first task uses a printed ArUco identity marker and a neighboring colored
indicator. The catalog only associates marker IDs with task entity IDs. Neither
the detector nor the verifier accepts scene state or target poses as evidence.
This is a deliberately bounded visual task, not open-world device recognition.
``dark`` describes a visibly dark indicator; it does not prove power is off.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np


PANEL_WIDTH = 960
PANEL_HEIGHT = 640
MARKER_X = 96
MARKER_Y = 160
MARKER_SIZE = 320
INDICATOR_CENTER = (704, 320)
INDICATOR_RADIUS = 88
GUARD_CENTERS = ((584, 200), (824, 200), (824, 440), (584, 440))
KNOWN_STATES = ("red", "green", "dark")
DICTIONARY_NAME = "DICT_4X4_50"


def _cv2():
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Visual inspection requires OpenCV with aruco (available in env_isaaclab)") from exc
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("Visual inspection requires OpenCV aruco support")
    return cv2


def public_inspection_catalog(value: list[dict] | dict | None) -> list[dict]:
    """Project an explicitly supplied catalog to identity-only public facts."""
    if value is None:
        return []
    rows = list(value.values()) if isinstance(value, dict) else value
    if not isinstance(rows, list):
        raise ValueError("Inspection catalog must be a list or identity mapping")
    result, entities, markers = [], set(), set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Inspection catalog entries must be objects")
        entity, marker = row.get("entity_id"), row.get("marker_id")
        if not isinstance(entity, str) or not entity or len(entity) > 100:
            raise ValueError("Inspection entity_id must be a nonempty string")
        if isinstance(marker, bool) or not isinstance(marker, int) or not 0 <= marker < 50:
            raise ValueError("Inspection marker_id must be an integer from 0 to 49")
        if entity in entities or marker in markers:
            raise ValueError("Inspection identities and marker IDs must be unique")
        entities.add(entity)
        markers.add(marker)
        result.append({"entity_id": entity, "marker_id": marker})
    return result


def make_inspection_panel(marker_id: int, indicator_state: str, *, entity_label: str = "") -> np.ndarray:
    """Create a calibration-pattern RGB texture; used by scene authoring/tests."""
    cv2 = _cv2()
    public_inspection_catalog([{"entity_id": entity_label or "panel", "marker_id": marker_id}])
    colors = {"red": (235, 25, 20), "green": (20, 220, 40), "dark": (45, 45, 45),
              "unknown": (235, 175, 20)}
    if indicator_state not in colors:
        raise ValueError("Indicator state must be red, green, dark, or unknown")
    image = np.full((PANEL_HEIGHT, PANEL_WIDTH, 3), 245, dtype=np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICTIONARY_NAME))
    marker = cv2.aruco.generateImageMarker(dictionary, marker_id, MARKER_SIZE)
    image[MARKER_Y:MARKER_Y + MARKER_SIZE, MARKER_X:MARKER_X + MARKER_SIZE] = marker[..., None]
    cv2.circle(image, INDICATOR_CENTER, 112, (12, 12, 12), thickness=-1)
    cv2.circle(image, INDICATOR_CENTER, 101, (245, 245, 245), thickness=-1)
    cv2.circle(image, INDICATOR_CENTER, INDICATOR_RADIUS, colors[indicator_state], thickness=-1)
    for x, y in GUARD_CENTERS:
        cv2.rectangle(image, (x - 14, y - 14), (x + 14, y + 14), (12, 12, 12), thickness=-1)
    cv2.putText(image, entity_label or f"DEVICE {marker_id}", (100, 90), cv2.FONT_HERSHEY_SIMPLEX,
                1.8, (20, 20, 20), thickness=3, lineType=cv2.LINE_AA)
    cv2.putText(image, "INDICATOR", (565, 545), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, (20, 20, 20), thickness=2, lineType=cv2.LINE_AA)
    return image


def _read_rgb(frame: dict, image: Any) -> np.ndarray:
    if image is None:
        path = frame.get("image_path")
        if not isinstance(path, str) or not path:
            raise ValueError("NO_RECORDED_RGB")
        image = path
    if isinstance(image, (str, Path)):
        from PIL import Image
        with Image.open(image) as source:
            result = np.array(source.convert("RGB"))
    else:
        result = np.asarray(image)
    if result.ndim != 3 or result.shape[2] < 3 or min(result.shape[:2]) < 8:
        raise ValueError("INVALID_RGB_SHAPE")
    if result.dtype != np.uint8:
        raise ValueError("RGB_MUST_BE_UINT8")
    return np.ascontiguousarray(result[..., :3])


def _base_observation(frame: dict, entry: dict, reason: str) -> dict:
    return {
        **entry, "kind": "visual_indicator", "actor": frame.get("actor"),
        "carrier": frame.get("carrier", frame.get("actor")),
        "time": frame.get("time"), "epoch": frame.get("epoch"), "evidence_id": frame.get("id"),
        "identity_confirmed": False, "indicator_state": "unknown", "usable": False,
        "reason": reason, "quality": {},
        "source": "rendered_onboard_rgb_pixels", "catalog_basis": "declared_marker_identity_prior",
        "observer_pose": frame.get("camera_pose"),
        "limitations": "Finite marked-panel task; dark is visual appearance, not an equipment-power diagnosis.",
    }


def analyze_visual_frame(frame: dict, catalog: list[dict] | dict, image: Any = None,
                         *, min_marker_side_px: float = 24.0) -> list[dict]:
    """Decode identity and indicator pixels for one trusted sensor record.

    Unknown entries are returned for unseen registered targets. An unknown is
    a statement about this image, never a claim that the target does not exist.
    ``image`` can be an RGB uint8 array, a trusted local path, or omitted to use
    the sensor record's ``image_path``. No scene-derived state is consulted.
    """
    entries = public_inspection_catalog(catalog)
    if not entries:
        return []
    try:
        rgb = _read_rgb(frame, image)
    except ValueError as exc:
        return [_base_observation(frame, entry, str(exc)) for entry in entries]
    except OSError:
        return [_base_observation(frame, entry, "RECORDED_RGB_UNAVAILABLE") for entry in entries]
    cv2 = _cv2()
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICTIONARY_NAME))
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    detector = cv2.aruco.ArucoDetector(dictionary, parameters)
    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    detections: dict[int, list[np.ndarray]] = {}
    for corner, identifier in zip(corners, [] if ids is None else ids.reshape(-1)):
        detections.setdefault(int(identifier), []).append(np.asarray(corner, dtype=np.float32).reshape(4, 2))
    marker_template = np.float32([[MARKER_X, MARKER_Y], [MARKER_X + MARKER_SIZE - 1, MARKER_Y],
                                 [MARKER_X + MARKER_SIZE - 1, MARKER_Y + MARKER_SIZE - 1],
                                 [MARKER_X, MARKER_Y + MARKER_SIZE - 1]])
    yy, xx = np.mgrid[:PANEL_HEIGHT, :PANEL_WIDTH]
    radius = np.hypot(xx - INDICATOR_CENTER[0], yy - INDICATOR_CENTER[1])
    core = radius <= INDICATOR_RADIUS * .66
    ring = (radius >= 104) & (radius <= 109)
    white_reference = (radius >= 116) & (radius <= 126)
    observations = []
    for entry in entries:
        result = _base_observation(frame, entry, "IDENTITY_NOT_VISIBLE")
        observations.append(result)
        found = detections.get(entry["marker_id"], [])
        if not found:
            continue
        if len(found) != 1:
            result["reason"] = "AMBIGUOUS_DUPLICATE_IDENTITY"
            continue
        corner = found[0]
        sides = np.linalg.norm(corner - np.roll(corner, -1, axis=0), axis=1)
        result.update(identity_confirmed=True, marker_corners_px=corner.round(3).tolist())
        result["quality"]["marker_min_side_px"] = round(float(sides.min()), 3)
        if sides.min() < min_marker_side_px:
            result["reason"] = "TARGET_TOO_SMALL"
            continue
        to_template = cv2.getPerspectiveTransform(corner, marker_template)
        to_image = cv2.getPerspectiveTransform(marker_template, corner)
        rectified = cv2.warpPerspective(rgb, to_template, (PANEL_WIDTH, PANEL_HEIGHT), flags=cv2.INTER_LINEAR)
        visibility = cv2.warpPerspective(np.ones(rgb.shape[:2], dtype=np.uint8), to_template,
                                         (PANEL_WIDTH, PANEL_HEIGHT), flags=cv2.INTER_NEAREST)
        indicator_quad = np.float32([[[568, 184], [840, 184], [840, 456], [568, 456]]])
        result["indicator_quad_px"] = cv2.perspectiveTransform(indicator_quad, to_image)[0].round(3).tolist()
        relevant = core | ring | white_reference
        visible_fraction = float((visibility[relevant] > 0).mean())
        result["quality"]["indicator_visible_fraction"] = round(visible_fraction, 4)
        if visible_fraction < .995:
            result["reason"] = "INDICATOR_CLIPPED"
            continue
        luminance = np.mean(rectified.astype(np.float32), axis=2)
        reference = float(np.median(luminance[white_reference]))
        dark_limit = max(45.0, reference * .48)
        ring_fraction = float((luminance[ring] < dark_limit).mean())
        guards = [float((luminance[y-8:y+9, x-8:x+9] < dark_limit).mean()) for x, y in GUARD_CENTERS]
        result["quality"].update(reference_brightness=round(reference, 2),
                                  ring_visible_fraction=round(ring_fraction, 4),
                                  guard_min_fraction=round(min(guards), 4))
        if reference < 90 or ring_fraction < .65 or min(guards) < .7:
            result["reason"] = "INDICATOR_REFERENCE_OCCLUDED_OR_UNREADABLE"
            continue
        pixels = rectified[core].astype(np.float32)
        med = np.median(pixels, axis=0)
        red = (pixels[:, 0] > 1.65 * np.maximum(pixels[:, 1], 1)) & (pixels[:, 0] > 1.65 * np.maximum(pixels[:, 2], 1)) & (pixels[:, 0] > 75)
        green = (pixels[:, 1] > 1.65 * np.maximum(pixels[:, 0], 1)) & (pixels[:, 1] > 1.45 * np.maximum(pixels[:, 2], 1)) & (pixels[:, 1] > 70)
        dark = (pixels.max(axis=1) - pixels.min(axis=1) < 30) & (pixels.max(axis=1) < min(100, reference * .55))
        supports = {"red": float(red.mean()), "green": float(green.mean()), "dark": float(dark.mean())}
        result["quality"].update(indicator_median_rgb=med.round(2).tolist(), pixel_support=supports)
        state, support = max(supports.items(), key=lambda item: item[1])
        if support < .85:
            result["reason"] = "INDICATOR_APPEARANCE_AMBIGUOUS"
            continue
        result.update(indicator_state=state, usable=True, reason="VISIBLE_IDENTITY_AND_INDICATOR")
    return observations


def verify_visual_inspection(observations: list[dict], contract: dict, *, actor: str, epoch: int,
                             since: float, now: float, ttl: float = 15.0) -> dict:
    """Verify fresh own observations; no arrival-only or self-declared success.

    Two distinct recent observations are required by default. Unknown or
    conflicting latest observations prevent an earlier pair from granting
    success. AB checks each persistent sensor's temporal stream separately;
    either may verify while its partner is unknown. Conflicting latest usable
    colors across the two streams block verification. The physical carrier,
    epoch, freshness and post-start gates still apply to every selected frame.
    """
    entity = contract.get("entity_id")
    minimum = contract.get("min_observations", 2)
    allowed = contract.get("allowed_states", list(KNOWN_STATES))
    if (contract.get("kind", "visual_indicator") != "visual_indicator" or not isinstance(entity, str)
            or isinstance(minimum, bool) or not isinstance(minimum, int) or not 1 <= minimum <= 8
            or not isinstance(allowed, list) or not allowed or any(state not in KNOWN_STATES for state in allowed)):
        raise ValueError("Invalid finite visual-inspection contract")
    if actor not in ("A", "B", "AB") or not all(math.isfinite(float(v)) for v in (since, now, ttl)) or ttl <= 0:
        raise ValueError("Invalid visual verification execution context")
    result = {"verified": False, "status": "unknown", "entity_id": entity,
              "indicator_state": "unknown", "evidence_ids": [], "reason": "FRESH_OWN_VISUAL_EVIDENCE_REQUIRED"}
    eligible = []
    for row in observations:
        stamp = row.get("time")
        own = row.get("carrier", row.get("actor")) == actor
        own = own and (row.get("actor") in ("A", "B") if actor == "AB" else row.get("actor") == actor)
        if (row.get("entity_id") != entity or row.get("epoch") != epoch or not own
                or not isinstance(stamp, (int, float)) or not math.isfinite(stamp)
                or not since < stamp <= now + 1e-9 or now - stamp > ttl or not row.get("evidence_id")):
            continue
        eligible.append(row)
    def check_stream(rows, sensor_actor):
        checked = {**result, "evidence_ids": [], "sensor_actor": sensor_actor,
                   "actor": actor, "carrier": actor, "epoch": epoch}
        unique = {}
        for row in sorted(rows, key=lambda item: (item["time"], str(item["evidence_id"]))):
            unique[row["evidence_id"]] = row
        latest = list(unique.values())[-minimum:]
        checked["evidence_ids"] = [row["evidence_id"] for row in latest]
        if len(latest) < minimum or len({row["time"] for row in latest}) < minimum:
            return checked
        if any(not row.get("identity_confirmed") or not row.get("usable") or row.get("indicator_state") not in allowed for row in latest):
            checked["reason"] = "LATEST_VISUAL_OBSERVATION_UNUSABLE"
            return checked
        states = {row["indicator_state"] for row in latest}
        if len(states) != 1:
            checked.update(status="conflict", reason="CONFLICTING_RECENT_INDICATOR_STATES")
            return checked
        checked.update(verified=True, status="verified", indicator_state=latest[-1]["indicator_state"],
                       reason="IDENTITY_AND_STATE_CONFIRMED_BY_FRESH_OWN_RGB", measured_at=latest[-1]["time"],
                       evidence_basis="pixel_detection_not_scene_state_or_model_self_report")
        return checked

    if actor != "AB":
        return check_stream(eligible, actor)

    streams = {sensor: [row for row in eligible if row["actor"] == sensor] for sensor in ("A", "B")}
    checked = {sensor: check_stream(rows, sensor) for sensor, rows in streams.items()}
    latest_known = []
    for rows in streams.values():
        if not rows:
            continue
        latest = max(rows, key=lambda item: (item["time"], str(item["evidence_id"])))
        if (latest.get("identity_confirmed") and latest.get("usable")
                and latest.get("indicator_state") in KNOWN_STATES):
            latest_known.append(latest)
    summaries = {sensor: {key: value[key] for key in ("verified", "status", "reason", "evidence_ids")}
                 for sensor, value in checked.items()}
    if len({row["indicator_state"] for row in latest_known}) > 1:
        return {**result, "status": "conflict", "reason": "CONFLICTING_LATEST_SENSOR_INDICATOR_STATES",
                "actor": actor, "carrier": actor, "epoch": epoch,
                "evidence_ids": [row["evidence_id"] for row in latest_known], "sensor_streams": summaries}
    verified = [value for value in checked.values() if value["verified"]]
    if verified:
        # Stable tie break, always returning one real sensor's temporal pair.
        chosen = sorted(verified, key=lambda value: (-value["measured_at"], value["sensor_actor"]))[0]
    else:
        # Preserve a temporal conflict, or the most recent attempted stream's
        # reason. An unseen partner does not replace a useful diagnostic.
        chosen = max(checked.values(), key=lambda value: (
            value["status"] == "conflict",
            max((row["time"] for row in streams[value["sensor_actor"]]), default=-math.inf)))
    return {**chosen, "sensor_streams": summaries}
