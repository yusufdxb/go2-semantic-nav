"""Pure logic of primitive_server (no ROS): request parsing, hard limits, geofence, heartbeat,
and the one-at-a-time execution loop over an injected motion backend.

Contract: docs/autonomous_lab.md, section "Motion interface (primitive_server)". The limits
below are the contract's table; tests pin them. The backend is the installed MOSAIC Go2Robot
plus its lease (mosaic_backend.py) on the robot, a fake in tests. This module never commands
a velocity; it only starts the backend's qualified primitives and polls them.
"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol

PROTOCOL_VERSION = 1

# -- hard limits (contract table), enforced here again whatever the runner sent -------------
TURN_MAX_RAD = math.pi / 2          # abs per request
WALK_MIN_M = 0.10
WALK_MAX_M = 1.0
BACKUP_MIN_M = 0.10                 # Go2Robot.start_backup refuses below min_walk_step_m (0.1)
BACKUP_MAX_M = 0.3                  # backup_max_m (mosaic_core limits SPEED_CAP.backup_max_m)
HOLD_MAX_S = 900.0
HEARTBEAT_TIMEOUT_S = 1.5
GEOFENCE_M_DEFAULT = 2.5
ID_MAX_LEN = 128

KINDS = ('turn', 'walk', 'backup', 'stand', 'sit', 'hold', 'nav_goal')
TRANSLATING = ('walk', 'backup', 'nav_goal')   # the geofence predicts a new position

# deadline_s: the runner's wall-time budget for one request. Missing: the default below.
# Above the cap: clamped to the cap (a request never runs longer than this).
DEFAULT_DEADLINE_S = {'turn': 15.0, 'walk': 15.0, 'backup': 10.0, 'stand': 10.0,
                      'sit': 10.0, 'nav_goal': 120.0}
MAX_DEADLINE_S = {'turn': 30.0, 'walk': 30.0, 'backup': 20.0, 'stand': 20.0, 'sit': 20.0,
                  'nav_goal': 300.0}
HOLD_DEADLINE_SLACK_S = 10.0

POLL_S = 0.05                 # loop period: beats the lease (liveness 0.25 s) and ticks the motion
CANCEL_CONFIRM_S = 6.0        # after a cancel, wait this long for the motion to finish


@dataclass
class Request:
    id: str
    kind: str
    args: dict
    deadline_s: float


Pose = tuple   # (x, y, yaw) in odom


def _num(v) -> Optional[float]:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def parse_request(raw: str) -> tuple:
    """(Request, None) or (None, (id_or_None, reason)). Applies every hard limit."""
    try:
        msg = json.loads(raw)
    except (TypeError, ValueError):
        return None, (None, 'bad_json')
    if not isinstance(msg, dict):
        return None, (None, 'bad_json')
    rid = msg.get('id')
    if not isinstance(rid, str) or not rid or len(rid) > ID_MAX_LEN:
        return None, (None, 'bad_id')
    if msg.get('v') != PROTOCOL_VERSION:
        return None, (rid, f'bad_version: want {PROTOCOL_VERSION}')
    kind = msg.get('kind')
    if kind not in KINDS:
        return None, (rid, f'bad_kind: {kind!r}')
    args = msg.get('args', {})
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return None, (rid, 'bad_args')
    why, norm = check_limits(kind, args)
    if why:
        return None, (rid, why)
    d = msg.get('deadline_s')
    if kind == 'hold':
        cap = norm['s'] + HOLD_DEADLINE_SLACK_S
        default = cap
    else:
        cap, default = MAX_DEADLINE_S[kind], DEFAULT_DEADLINE_S[kind]
    if d is None:
        deadline = default
    else:
        deadline = _num(d)
        if deadline is None or deadline <= 0.0:
            return None, (rid, 'bad_deadline')
        deadline = min(deadline, cap)
    return Request(rid, kind, norm, deadline), None


def check_limits(kind: str, args: dict) -> tuple:
    """(None, normalized_args) or (reason, None)."""
    if kind == 'turn':
        r = _num(args.get('rad'))
        if r is None:
            return 'bad_args: rad', None
        if r == 0.0:
            return 'limit: turn rad is 0', None
        if abs(r) > TURN_MAX_RAD + 1e-9:
            return f'limit: abs(rad) {abs(r):.3f} > {TURN_MAX_RAD:.3f}', None
        return None, {'rad': r}
    if kind == 'walk':
        m = _num(args.get('m'))
        if m is None:
            return 'bad_args: m', None
        if not (WALK_MIN_M - 1e-9 <= m <= WALK_MAX_M + 1e-9):
            return f'limit: walk m {m:.3f} outside [{WALK_MIN_M}, {WALK_MAX_M}]', None
        return None, {'m': m}
    if kind == 'backup':
        m = _num(args.get('m'))
        if m is None:
            return 'bad_args: m', None
        if not (BACKUP_MIN_M - 1e-9 <= m <= BACKUP_MAX_M + 1e-9):
            return f'limit: backup m {m:.3f} outside [{BACKUP_MIN_M}, {BACKUP_MAX_M}]', None
        return None, {'m': m}
    if kind == 'hold':
        s = _num(args.get('s'))
        if s is None:
            return 'bad_args: s', None
        if not (0.0 < s <= HOLD_MAX_S):
            return f'limit: hold s {s:.1f} outside (0, {HOLD_MAX_S:.0f}]', None
        return None, {'s': s}
    if kind == 'nav_goal':
        vals = {k: _num(args.get(k)) for k in ('x', 'y', 'yaw')}
        if any(v is None for v in vals.values()):
            return 'bad_args: x, y, yaw', None
        return None, vals
    return None, {}   # stand, sit: no args


def predict_end(kind: str, args: dict, pose: Pose) -> tuple:
    """Predicted (x, y) in odom at the end of the request, from the current pose."""
    x, y, yaw = pose
    if kind == 'walk':
        return x + args['m'] * math.cos(yaw), y + args['m'] * math.sin(yaw)
    if kind == 'backup':
        return x - args['m'] * math.cos(yaw), y - args['m'] * math.sin(yaw)
    if kind == 'nav_goal':
        return args['x'], args['y']
    return x, y   # turn, stand, sit, hold: in place


class Geofence:
    """Origin = the session start pose (first request with odometry) or set explicitly.
    Refuses a request whose predicted end lies more than radius_m from the origin."""

    def __init__(self, radius_m: float = GEOFENCE_M_DEFAULT,
                 origin: Optional[tuple] = None) -> None:
        self.radius_m = float(radius_m)
        self.origin = None if origin is None else (float(origin[0]), float(origin[1]))

    def set_origin(self, pose: Pose) -> None:
        self.origin = (float(pose[0]), float(pose[1]))

    def check(self, kind: str, args: dict, pose: Optional[Pose]) -> Optional[str]:
        if pose is None:
            return 'odom_unavailable: geofence needs a fresh /odom pose'
        if self.origin is None:
            self.set_origin(pose)
        ex, ey = predict_end(kind, args, pose)
        d = math.hypot(ex - self.origin[0], ey - self.origin[1])
        if d > self.radius_m + 1e-9:
            return f'geofence: predicted end {d:.2f} m from origin > {self.radius_m:.2f} m'
        return None


class Heartbeat:
    def __init__(self, timeout_s: float = HEARTBEAT_TIMEOUT_S) -> None:
        self.timeout_s = float(timeout_s)
        self.last: Optional[float] = None
        self._lock = threading.Lock()

    def beat(self, t: float) -> None:
        with self._lock:
            self.last = t

    def age(self, t: float) -> Optional[float]:
        with self._lock:
            return None if self.last is None else t - self.last

    def fresh(self, t: float) -> bool:
        a = self.age(t)
        return a is not None and a <= self.timeout_s


class MotionHandle(Protocol):     # Go2Robot's _Motion / TurnEscape / StepOut* duck type
    def done(self) -> bool: ...
    def result(self) -> dict: ...
    def cancel(self, reason: str) -> bool: ...
    def settled(self) -> Optional[bool]: ...


class Backend(Protocol):
    def motion_block(self) -> Optional[str]: ...          # why no motion may start now
    def arm(self, req_id: str, kind: str) -> Optional[str]: ...   # lease; None = held
    def start(self, kind: str, args: dict) -> MotionHandle: ...
    def beat(self) -> None: ...
    def supervision_problem(self) -> Optional[str]: ...   # guardian fire, lease loss
    def safety_stop(self, since: float) -> Optional[str]: ...  # e-stop, bridge stop
    def release(self, handle: Optional[MotionHandle], kind: str) -> None: ...
    def shutdown(self) -> None: ...


class HoldHandle:
    """hold: the robot stays still for s seconds with the lease kept. Commands nothing."""

    def __init__(self, seconds: float, clock: Callable[[], float]) -> None:
        self.clock, self.t0, self.s = clock, clock(), float(seconds)
        self._end: Optional[tuple] = None

    def done(self) -> bool:
        if self._end is None and self.clock() - self.t0 >= self.s:
            self._end = (True, 'held')
        return self._end is not None

    def result(self) -> dict:
        ok, reason = self._end or (False, 'running')
        return {'ok': ok, 'reason': reason, 'held_s': round(self.clock() - self.t0, 3)}

    def cancel(self, reason: str) -> bool:
        if self._end is not None:
            return False
        self._end = (False, f'cancelled: {reason}')
        return True

    def settled(self) -> Optional[bool]:
        return True


def _pose_json(p: Optional[Pose]) -> Optional[dict]:
    if p is None:
        return None
    return {'x': round(p[0], 4), 'y': round(p[1], 4), 'yaw': round(p[2], 4)}


def _jsonable(v):
    try:
        json.dumps(v)
        return v
    except (TypeError, ValueError):
        return json.loads(json.dumps(v, default=str))


SAFETY_REASON_MARKERS = ('shield', 'estop', 'safety', 'guardian', 'supervision', 'lease',
                         'inhibited')


@dataclass
class Runner:
    """One request at a time. try_begin() is non-blocking (ROS callback); run() blocks (worker)."""

    backend: Backend
    odom_pose: Callable[[], Optional[Pose]]
    geofence: Geofence = field(default_factory=Geofence)
    heartbeat: Heartbeat = field(default_factory=Heartbeat)
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    nav_goal_enabled: bool = False
    poll_s: float = POLL_S
    cancel_confirm_s: float = CANCEL_CONFIRM_S

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        self.active: Optional[Request] = None
        self.stopping = threading.Event()
        self.last_safety: Optional[str] = None

    # -- admission (non-blocking) --

    def reject(self, rid: Optional[str], kind: Optional[str], reason: str) -> dict:
        return {'v': PROTOCOL_VERSION, 'id': rid, 'kind': kind, 'ok': False,
                'reason': f'rejected: {reason}', 'seconds': 0.0,
                'odom_start': _pose_json(self.odom_pose()), 'odom_end': None}

    def try_begin(self, raw: str) -> tuple:
        """(Request, None): accepted, now busy; the caller must run() it.
        (None, result): rejected."""
        req, err = parse_request(raw)
        if err is not None:
            return None, self.reject(err[0], None, err[1])
        if self.stopping.is_set():
            return None, self.reject(req.id, req.kind, 'shutting_down')
        if not self.heartbeat.fresh(self.clock()):
            return None, self.reject(req.id, req.kind, 'heartbeat_stale')
        if req.kind == 'nav_goal' and not self.nav_goal_enabled:
            return None, self.reject(req.id, req.kind, 'nav_goal_disabled')
        with self._lock:
            if self.active is not None:
                return None, self.reject(req.id, req.kind, f'busy: {self.active.id}')
            pose = self.odom_pose()
            if self.geofence.origin is None and pose is not None:
                self.geofence.set_origin(pose)      # the session start pose
            if req.kind in TRANSLATING:
                why = self.geofence.check(req.kind, req.args, pose)
                if why:
                    return None, self.reject(req.id, req.kind, why)
            elif req.kind == 'turn' and pose is None:
                return None, self.reject(req.id, req.kind, 'odom_unavailable')
            self.active = req
        return req, None

    # -- execution (blocking, worker thread) --

    def run(self, req: Request) -> dict:
        try:
            return self._run(req)
        finally:
            with self._lock:
                self.active = None

    def _result(self, req, t0, pose0, ok, reason, mosaic=None, safety=None) -> dict:
        out = {'v': PROTOCOL_VERSION, 'id': req.id, 'kind': req.kind, 'ok': bool(ok),
               'reason': reason, 'seconds': round(self.clock() - t0, 3),
               'odom_start': _pose_json(pose0), 'odom_end': _pose_json(self.odom_pose()),
               'safety': safety}
        m = mosaic or {}
        if req.kind == 'turn':
            out['turned_rad'] = m.get('turned_rad')
        elif req.kind in ('walk', 'backup'):
            out['walked_m'] = m.get('walked_m')
        elif req.kind == 'hold':
            out['held_s'] = m.get('held_s')
        if mosaic is not None:
            out['mosaic'] = _jsonable(mosaic)
        return out

    def _run(self, req: Request) -> dict:
        t0, pose0 = self.clock(), self.odom_pose()
        why = self.backend.motion_block()
        if why:
            self.last_safety = why
            return self._result(req, t0, pose0, False, f'blocked: {why}', safety=why)
        why = self.backend.arm(req.id, req.kind)
        if why:
            return self._result(req, t0, pose0, False, f'lease: {why}')
        handle = None
        cancel, safety, cancel_t = None, None, None
        try:
            if req.kind == 'hold':
                handle = HoldHandle(req.args['s'], self.clock)
            else:
                handle = self.backend.start(req.kind, req.args)
            while True:
                self.backend.beat()
                if handle.done():
                    break
                now = self.clock()
                if cancel is None:
                    sup = self.backend.supervision_problem()
                    stop = self.backend.safety_stop(t0)
                    if sup:
                        # SupervisedSkill's own cancel text: Go2Robot latches the e-stop on it
                        cancel, safety = f'supervision: {sup}', f'supervision: {sup}'
                    elif stop:
                        cancel, safety = f'autolab: safety stop: {stop}', stop
                    elif not self.heartbeat.fresh(now):
                        cancel = 'autolab: heartbeat lost'
                    elif self.stopping.is_set():
                        cancel = 'autolab: shutdown'
                    elif now - t0 > req.deadline_s:
                        cancel = 'autolab: deadline'
                    if cancel is not None:
                        cancel_t = now
                        handle.cancel(cancel)
                elif now - cancel_t > self.cancel_confirm_s:
                    break     # stop not confirmed: release() fails safe (guardian fires)
                self.sleep(self.poll_s)
        except Exception as exc:  # noqa: BLE001 - a backend failure ends the request, not the node
            cancel = cancel or f'autolab: backend error: {type(exc).__name__}: {exc}'
            if handle is not None:
                try:
                    handle.cancel(cancel)
                except Exception:  # noqa: BLE001
                    pass
        finally:
            self.backend.release(handle, req.kind)
        res = {}
        if handle is not None:
            try:
                res = dict(handle.result() or {})
            except Exception:  # noqa: BLE001
                res = {}
        late = self.backend.safety_stop(t0)
        safety = safety or late
        reason = str(res.get('reason') or '')
        if safety is None and res.get('safety_stop'):
            safety = reason or 'safety_stop'
        if safety is None and any(k in reason for k in ('shield',)):
            safety = reason
        ok = bool(res.get('ok')) and cancel is None and safety is None
        if cancel is not None:
            reason = cancel if not reason else f'{cancel} ({reason})'
        if safety is not None:
            self.last_safety = safety
        return self._result(req, t0, pose0, ok, reason or ('done' if ok else 'failed'),
                            mosaic=res, safety=safety)
