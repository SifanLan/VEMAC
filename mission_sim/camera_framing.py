"""Presentation-only camera poses from the current measured active bodies.

No simulator state, mission graph, sensor or controller is modified. Camera
framing is deliberately not an observation supplied to any robot agent.
"""
from __future__ import annotations

import math


def fixed_scene_camera(scenario, *, width, height, focal_length=25.,
                       horizontal_aperture=36., padding=1.12):
    """Fit the complete authored field in a fixed presentation camera.

    The private scene geometry is used only to aim this recording camera. The
    returned framing is never supplied as an agent observation or sensor pose.
    Fit all eight 3-D corners, including elevated structures, with a perspective
    margin; the measured-team follow camera keeps its independent framing.
    """
    if any(not math.isfinite(value) or value <= 0
           for value in (width, height, focal_length, horizontal_aperture, padding)) or padding < 1:
        raise ValueError("Global camera dimensions, optics and padding must be finite and positive")
    points = []
    bounds = scenario.get("evaluation", {}).get("bounds_xy")
    if bounds is not None:
        if len(bounds) != 4 or any(not math.isfinite(value) for value in bounds):
            raise ValueError("Global camera field bounds must have four finite coordinates")
        x0, y0, x1, y1 = bounds
        if x0 >= x1 or y0 >= y1:
            raise ValueError("Global camera field bounds must be ordered")
        points.extend(((x0, y0, 0.), (x1, y1, 1.5)))
    for obstacle in scenario.get("obstacles", []):
        center, size = obstacle["center"], obstacle["size"]
        points.extend(tuple(float(c) + sign * float(s) / 2 for c, s in zip(center, size))
                      for sign in (-1, 1))
    for node in scenario.get("graph", {}).get("nodes", {}).values():
        xy = node.get("xy")
        if xy:
            points.append((float(xy[0]), float(xy[1]), 0.))
    if not points or any(len(point) != 3 or not all(math.isfinite(v) for v in point) for point in points):
        raise ValueError("Global camera needs finite scene geometry")
    lows = [min(point[axis] for point in points) for axis in range(3)]
    highs = [max(point[axis] for point in points) for axis in range(3)]
    # Even flat fixtures retain enough height for the robot above the support.
    highs[2] = max(1.5, highs[2]) + .6
    center = [(low + high) / 2 for low, high in zip(lows, highs)]
    angle = math.radians(15.)
    sine, cosine = math.sin(angle), math.cos(angle)
    tangent_x = horizontal_aperture / (2 * focal_length)
    tangent_y = tangent_x * height / width
    distance = 1.
    for x in (lows[0], highs[0]):
        for y in (lows[1], highs[1]):
            for z in (lows[2], highs[2]):
                dx, dy, dz = x-center[0], y-center[1], z-center[2]
                depth_offset = dy*sine-dz*cosine
                up = dy*cosine+dz*sine
                distance = max(distance, padding*abs(dx)/tangent_x-depth_offset,
                               padding*abs(up)/tangent_y-depth_offset)
    return {"camera_eye": [center[0], center[1]-distance*sine, center[2]+distance*cosine],
            "camera_target": center, "bounds_xyz": [lows, highs],
            "focal_length_mm": float(focal_length),
            "horizontal_aperture_mm": float(horizontal_aperture), "padding": padding,
            "basis": "authored_scene_bounds_presentation_only", "fixed": True}


def measured_team_camera(states, *, minimum_span_m=4.5):
    bodies = []
    for actor, state in sorted(states.items()):
        if not state.get("active"):
            continue
        pose = state.get("pose", [])
        values = list(pose[:2]) + [state.get("z")]
        if len(values) != 3 or any(isinstance(x, bool) or not isinstance(x, (int, float))
                                   or not math.isfinite(x) for x in values):
            continue
        bodies.append((actor, values))
    if not bodies:
        return None
    xs, ys, zs = zip(*(point for _, point in bodies))
    center = [(min(xs)+max(xs))/2, (min(ys)+max(ys))/2, (min(zs)+max(zs))/2]
    span = max(float(minimum_span_m), max(xs)-min(xs)+2.5, max(ys)-min(ys)+2.5)
    factor = span/4.5
    target = [center[0], center[1], max(0., center[2]-.15)]
    # A steep presentation view keeps the measured bodies visible behind
    # full-height corridor walls. The onboard cameras keep their own poses.
    eye = [target[0]-.7*factor, target[1]-.9*factor, target[2]+7.2*factor]
    return {"camera_eye": eye, "camera_target": target, "span_m": span,
            "actors": [actor for actor, _ in bodies],
            "basis": "current_measured_active_bodies_presentation_only"}
