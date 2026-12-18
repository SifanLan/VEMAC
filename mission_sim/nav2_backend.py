"""Optional real Nav2 planning across the ROS 3.10 / Isaac 3.11 ABI boundary.

This adapter reads a frozen observed grid. It never writes a map, moves robots,
marks a task done, or authorizes a path. Nav2 candidates are not controller jobs.
"""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import queue
import shlex
import subprocess
import threading
import uuid


class NavigationBackendUnavailable(RuntimeError):
    pass


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def observed_grid_message(service, *, now, max_cells=250000):
    """Keep unknown/stale/conflicting geometry explicit in an OccupancyGrid.

    Static support retention must be explicitly published by the input snapshot.
    No interpolation or image-like hole filling is performed.
    """
    r = service.get("resolution_m")
    rows = service.get("grid_cells")
    ttl = service.get("ttl_s")
    if not _finite(now) or now < 0 or not _finite(r) or r <= 0 or not isinstance(rows, list) or not rows:
        raise ValueError("OBSERVED_GRID_UNAVAILABLE")
    if not _finite(ttl) or ttl <= 0:
        raise ValueError("OBSERVED_GRID_TTL_UNAVAILABLE")
    static = service.get("static_observed_support") is True
    cells = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("INVALID_OBSERVED_CELL")
        ix, iy = row.get("ix"), row.get("iy")
        if any(isinstance(v, bool) or not isinstance(v, int) for v in (ix, iy)):
            raise ValueError("INVALID_OBSERVED_CELL_INDEX")
        stamp = row.get("time")
        state = row.get("state")
        value = -1
        if row.get("conflict") or state == "occupied":
            value = 100
        elif (state == "free" and row.get("evidence_id") and _finite(stamp) and 0 <= stamp <= now
              and (static or now-stamp <= ttl)):
            value = 0
        # Repeated cells merge conservatively; no occupied/unknown is cleared.
        key = (ix, iy)
        old = cells.get(key)
        cells[key] = value if old is None else 100 if 100 in (old, value) else -1 if -1 in (old, value) else 0
    minx, maxx = min(k[0] for k in cells), max(k[0] for k in cells)
    miny, maxy = min(k[1] for k in cells), max(k[1] for k in cells)
    width, height = maxx-minx+1, maxy-miny+1
    if width*height > max_cells:
        raise ValueError("OBSERVED_GRID_EXCEEDS_BOUNDED_QUERY_SIZE")
    data = [-1]*(width*height)
    for (ix, iy), value in cells.items():
        data[(iy-miny)*width+(ix-minx)] = value
    return {"frame": "map", "resolution": float(r), "origin": [minx*r, miny*r],
            "width": width, "height": height, "data": data,
            "revision": service.get("map_revision"), "observed_at": now,
            "scope": "published_xy_occupancy_only_not_multilevel_support_or_dynamics",
            "static_observed_support": static}


def request_from_snapshot(role, view, mission, *, actor, target, profile=None):
    """Only a current role-visible candidate can become a Nav2 query."""
    if role not in ("coordinator", "A", "B", "AB"):
        raise ValueError("UNKNOWN_ROLE")
    if actor not in ("A", "B", "AB") or (role in ("A", "B", "AB") and actor != role):
        raise ValueError("ACTOR_NOT_IN_ROLE_VIEW")
    robot = mission.get("robots", {}).get(actor, {})
    active = mission.get("topology_snapshot", {}).get("active_workers")
    if not robot.get("active") or (active is not None and actor not in active):
        raise ValueError("INACTIVE_TOPOLOGY_WORKER")
    if not robot.get("measured"):
        raise ValueError("MEASURED_START_POSE_UNAVAILABLE")
    pose = robot.get("pose")
    if not isinstance(pose, (list, tuple)) or len(pose) != 3 or not all(map(_finite, pose)):
        raise ValueError("MEASURED_START_POSE_UNAVAILABLE")
    candidates = view.get("exploration", {}).get("candidates", {}).get(actor, [])
    candidate = next((row for row in candidates if row.get("id") == target), None)
    if candidate is None:
        raise ValueError("TARGET_NOT_IN_ROLE_VISIBLE_CANDIDATES")
    if candidate.get("epoch") != mission.get("epoch"):
        raise ValueError("STALE_CANDIDATE_EPOCH")
    generation = mission.get("topology_snapshot", {}).get("authority_generation",
                    mission.get("authority", {}).get("generation"))
    if candidate.get("generation", generation) != generation:
        raise ValueError("STALE_CANDIDATE_AUTHORITY")
    xy = candidate.get("xy")
    if not isinstance(xy, (list, tuple)) or len(xy) != 2 or not all(map(_finite, xy)):
        raise ValueError("INVALID_OBSERVED_TARGET")
    geometry = copy.deepcopy(view.get("_configuration_service", {}))
    now = mission.get("time")
    revision = geometry.get("map_revision")
    if isinstance(revision, bool) or not isinstance(revision, int) or revision < 0:
        raise ValueError("OBSERVED_MAP_REVISION_UNAVAILABLE")
    stamp = candidate.get("observed_at")
    if not _finite(stamp) or not _finite(now) or stamp < 0 or stamp > now:
        raise ValueError("CANDIDATE_OBSERVATION_TIME_UNAVAILABLE")
    grid = observed_grid_message(geometry, now=now)
    envelope = geometry.get("envelopes", {}).get(actor, {})
    profile = copy.deepcopy(profile or {})
    if "footprint" not in profile:
        length, width = envelope.get("length_m"), envelope.get("width_m")
        if not _finite(length) or not _finite(width) or min(length, width) <= 0:
            raise ValueError("DECLARED_FOOTPRINT_UNAVAILABLE")
        profile["footprint"] = [[length/2,width/2],[length/2,-width/2],[-length/2,-width/2],[-length/2,width/2]]
    if not _finite(profile.get("minimum_turning_radius")) or profile["minimum_turning_radius"] <= 0:
        raise ValueError("EXPLICIT_TURNING_RADIUS_REQUIRED")
    profile.setdefault("planner", "hybrid")
    profile["scope"] = "declared_geometric_planning_profile_not_measured_locomotion_capability"
    # Retain original positive occupancy and add current peers conservatively.
    # The peer centre is a published ideal pose, not scene geometry.
    r = grid["resolution"]
    for peer, state in mission.get("robots", {}).items():
        if peer == actor or not state.get("active"):
            continue
        other = state.get("pose")
        env = geometry.get("envelopes", {}).get(peer, {})
        if not isinstance(other, (list, tuple)) or len(other) != 3 or not all(map(_finite, other)):
            raise ValueError("ACTIVE_PEER_POSE_UNAVAILABLE")
        length, width = env.get("length_m"), env.get("width_m")
        if not _finite(length) or not _finite(width) or min(length,width) <= 0:
            raise ValueError("ACTIVE_PEER_FOOTPRINT_UNAVAILABLE")
        c, s = math.cos(other[2]), math.sin(other[2])
        # Half a cell diagonal prevents an occupied rectangle grazing a free cell.
        margin = r/math.sqrt(2)
        for iy in range(grid["height"]):
            y = grid["origin"][1]+(iy+.5)*r
            for ix in range(grid["width"]):
                x = grid["origin"][0]+(ix+.5)*r
                dx, dy = x-other[0], y-other[1]
                if abs(c*dx+s*dy) <= length/2+margin and abs(-s*dx+c*dy) <= width/2+margin:
                    grid["data"][iy*grid["width"]+ix] = 100
    yaw = candidate.get("yaw", pose[2])
    if not _finite(yaw):
        raise ValueError("INVALID_TARGET_HEADING")
    return {"op":"plan", "actor":actor, "map":grid, "start":list(pose), "goal":[*xy,float(yaw)],
            "epoch":mission.get("epoch"),
            "authority_generation":generation,
            "profile":profile, "target":target,
            "execution_authorized":False, "physical_impossibility_claim":False}


class Nav2PlanningClient:
    """One bounded stdio process; never loads CPython 3.10 ROS into Isaac."""
    def __init__(self, *, repository=None, overlay=None, timeout_s=6., startup_timeout_s=20., log_path=None):
        self.repository = Path(repository or Path(__file__).resolve().parents[1]).resolve()
        self.overlay = Path(overlay or self.repository.parent/'nav2_user_overlay/setup.sh').resolve()
        self.timeout_s, self.startup_timeout_s = float(timeout_s), float(startup_timeout_s)
        self.log_path = Path(log_path or self.repository/'outputs/diagnostics/nav2_sidecar.log')
        self._process = None
        self._stream = None
        self._responses = queue.Queue()
        self._lock = threading.RLock()
        self._health = {"status":"not_connected", "reason":"NOT_STARTED"}

    def _read(self, process, responses):
        try:
            for line in process.stdout:
                try:
                    row = json.loads(line)
                    if isinstance(row,dict):responses.put(row)
                except json.JSONDecodeError:
                    continue
        finally:
            responses.put({"_closed":True})

    def start(self):
        with self._lock:
            if self._process is not None:
                return copy.deepcopy(self._health)
            if not self.overlay.is_file():
                raise NavigationBackendUnavailable("NAV2_OVERLAY_SETUP_MISSING")
            self.log_path.parent.mkdir(parents=True,exist_ok=True)
            self._stream = self.log_path.open('a')
            command = '. '+shlex.quote(str(self.overlay))+'; exec /usr/bin/python3 '+shlex.quote(str(self.repository/'scripts/nav2_planner_sidecar.py'))
            env = {key:value for key,value in os.environ.items() if key in
                   ('HOME','USER','LANG','LC_ALL','TMPDIR')}
            env.update(PATH='/usr/bin:/bin:/usr/sbin:/sbin',PYTHONNOUSERSITE='1',ROS_LOCALHOST_ONLY='1',
                       ROS_DOMAIN_ID=str(200+os.getpid()%20))
            self._process = subprocess.Popen(['/bin/bash','--noprofile','--norc','-c',command],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self._stream,text=True,bufsize=1,env=env)
            self._responses = queue.Queue()
            self._reader = threading.Thread(target=self._read,args=(self._process,self._responses),daemon=True)
            self._reader.start()
            try:
                reply = self._exchange({'op':'health'},self.startup_timeout_s)
                if not reply.get('ok'):
                    raise NavigationBackendUnavailable(reply.get('reason','NAV2_NOT_READY'))
                self._health = {'status':'ready','reason':'REAL_NAV2_PLANNING_PROCESS',
                    'backend':reply.get('backend','nav2_smac_hybrid'),'scope':'read_only_path_assessment',
                    'execution_authorized':False,'controller_connected':False}
                return copy.deepcopy(self._health)
            except Exception:
                self.close()
                raise

    def _exchange(self, request, timeout):
        if self._process is None or self._process.poll() is not None:
            raise NavigationBackendUnavailable('NAV2_PROCESS_NOT_RUNNING')
        request = copy.deepcopy(request)
        identifier = uuid.uuid4().hex
        request['request_id'] = identifier
        try:
            self._process.stdin.write(json.dumps(request,allow_nan=False)+'\n')
            self._process.stdin.flush()
            # Queries are serialized. Late replies from a timed-out query are
            # ignored, never returned as the next request's path.
            import time
            deadline=time.monotonic()+timeout
            while True:
                remaining=deadline-time.monotonic()
                if remaining<=0:raise queue.Empty
                row=self._responses.get(timeout=remaining)
                if row.get('_closed'):raise NavigationBackendUnavailable('NAV2_PROCESS_CLOSED')
                if row.get('request_id')==identifier:return row
        except (queue.Empty,BrokenPipeError,OSError) as exc:
            raise NavigationBackendUnavailable('NAV2_REQUEST_TIMEOUT_OR_TRANSPORT_FAILURE') from exc

    def assess(self, request):
        with self._lock:
            if self._process is None:self.start()
            result=self._exchange(request,self.timeout_s)
            for key,expected in (('epoch',request.get('epoch')),
                                 ('authority_generation',request.get('authority_generation')),
                                 ('map_revision',request.get('map',{}).get('revision'))):
                if result.get(key)!=expected:
                    raise NavigationBackendUnavailable('NAV2_REPLY_DEPENDENCY_MISMATCH')
            result.update(execution_authorized=False,physical_impossibility_claim=False,candidate_only=True)
            return result

    def health(self):
        if self._process is not None and self._process.poll() is not None:
            return {'status':'unavailable','reason':'NAV2_PROCESS_EXITED','execution_authorized':False}
        return copy.deepcopy(self._health)

    def close(self):
        with self._lock:
            process=self._process
            if process is not None:
                try:
                    if process.poll() is None:self._exchange({'op':'shutdown'},2.)
                except NavigationBackendUnavailable:pass
                try:process.wait(timeout=4.)
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:process.wait(timeout=2.)
                    except subprocess.TimeoutExpired:process.kill();process.wait(timeout=2.)
                for stream in (process.stdin,process.stdout):
                    if stream:stream.close()
                self._reader.join(timeout=1.)
            if self._stream:self._stream.close()
            self._process=None
            self._health={'status':'not_connected','reason':'CLOSED'}

    def __enter__(self):self.start();return self
    def __exit__(self,*args):self.close()
