#!/usr/bin/env python3
"""Autonomous lab session runner (runs ON the robot computer). Contract: docs/autonomous_lab.md.

    autolab_runner.py --root ~/gsn_lab/sessions --session 20261207T150000Z [--stages 0-7] [--dry-run]
    autolab_runner.py --root ~/gsn_lab/sessions --resume 20261207T150000Z

Started detached by `run_lab.sh autonomous` (setsid nohup, through LabLink), so it keeps going if
the control link drops. State lives in the session folder:

  session.json   atomic checkpoint after every step (stage, step, attempts, budgets used)
  ledger.jsonl   append-only, fsynced: every plan, motion request/result, segment, fit, decision
  split.json     viewpoint/turn -> fit | heldout, written before any of its data is captured
  capture/<segment>/, results/<stage>/, logs/, pids/

Resume: preflight re-runs, the odometry origin is kept (if odometry was reset the geofence origin
becomes the current pose, logged), and the first unfinished step runs. A step that was running when
the runner died is repeated, never assumed done: motion steps target absolute poses, so a repeat
only moves what is left; capture folders of the dead attempt are set aside, never overwritten.

The runner never publishes a velocity. Motion = bounded JSON requests to primitive_server.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import planner as P  # noqa: E402
import segments as S  # noqa: E402
import transport as T  # noqa: E402
from transport import SystemProbe  # noqa: E402

STAGES = {  # number: (name, needs, robot, budget)  budget: attempts / motions / wall_s
    0: ("preflight", [], "still", {"attempts": 1, "motions": 0, "wall_s": 180}),
    1: ("bringup", [0], "still", {"attempts": 2, "motions": 2, "wall_s": 300}),
    2: ("survey", [1], "turns, one relocation walk", {"attempts": 2, "motions": 60, "wall_s": 1500}),
    3: ("latency", [1], "turns", {"attempts": 2, "motions": 3 * 2 * P.LATENCY_TURNS + 8, "wall_s": 1200}),
    4: ("viewpoints", [2], "walks", {"attempts": 2, "motions": 160, "wall_s": 2400}),
    5: ("calibrate", [4], "still", {"attempts": 2, "motions": 160, "wall_s": 5400}),
    6: ("evaluate", [5], "still", {"attempts": 2, "motions": 0, "wall_s": 900}),
    7: ("clockab", [1], "still", {"attempts": 1, "motions": 3, "wall_s": 1500}),   # 1 motion: sit before the A/B
    8: ("mapping", [6], "walks", {"attempts": 1, "motions": 0, "wall_s": 60}),
    9: ("grounding", [8], "still", {"attempts": 1, "motions": 0, "wall_s": 60}),
    10: ("semantic_nav", [9], "nav", {"attempts": 1, "motions": 0, "wall_s": 60}),
}
LATE_STAGES = (8, 9, 10)
# Stages 4 and 5 walk to planned viewpoints. Their motion budget is derived from the planned legs when a
# round is planned: ceil(LEG_FACTOR * planned legs) + PER_VIEW_EXTRA * viewpoints (re-plans from the
# measured pose, a stand after a cleared safety stop), and never above the hard ceiling below. The
# STAGES value is only the fallback before any plan exists.
LEG_FACTOR = 1.5
PER_VIEW_EXTRA = 3
MOTION_CEILING = {4: 450, 5: 250}
TRANSLATION_STAGES = (4, 5, 8, 10)   # need walks: refused once odometry jumped or was reset
ODOM_JUMP_M = 0.3                    # pose change while the robot is still that counts as an odometry jump
ODOM_JUMP_RAD = 0.3
RESULT_CANCEL_S = 6.0                # server: deadline, then cancel (<= 6 s), then lease release (<= 6 s)
RESULT_RELEASE_S = 6.0
RESULT_MARGIN_S = 3.0
DONE = ("passed", "failed", "skipped")
RELOCATE_MAX_M = 2.0         # an alternative observation area is at most this far from the current origin
MAX_RELOCATIONS = 2          # stage 4 recovery: at most this many alternative areas (relocate, resurvey, replan)
SESSION_RADIUS_M = 4.0       # no observation area farther than this from the session's first origin
RELOCATION_MOTIONS = 40      # motion budget added to stage 4 per relocation (walk legs + 8-heading resurvey)
SURVEY_ESCAPES = 2           # survey: blocked turns answered by one short escape move each, at most this many
SAFETY_REFUSAL = re.compile(r"geofence|limit|busy|invalid|reject|unknown kind|not enabled", re.I)
CLOCK_MIN_UNIX = 1767225600   # 2026-01-01: the Orin has no RTC and boots at 1970 unless run_lab.sh set it
GROOT_PATTERNS = ("mosaic_node", "mosaic_bt_runner", "groot_system.launch")
# go2_localization's relay, recognised by its package path / `ros2 run go2_localization`; the node NAME
# go2_state_relay_node is also used by the MOSAIC relay in autolab_safety.launch.py, so never match on it.
SECOND_RELAY_RE = re.compile(r"(^|[\s/])go2_localization([\s/]|$)")


@dataclass
class Config:
    lab: str = os.path.expanduser("~/gsn_lab")
    python: str = sys.executable
    recorder: list = field(default_factory=lambda: [sys.executable, os.path.expanduser("~/gsn_lab/bin/capture_recorder.py")])
    recorder_extra: list = field(default_factory=list)   # --intrinsics/--extrinsics/--latency-s (set by bringup files)
    intrinsics: str = ""              # default: the files `jetson_lab.sh autoup` writes into the session folder
    extrinsics: str = ""
    latency_s: str = ""
    bringup_cmd: list = field(default_factory=lambda: ["bash", os.path.expanduser("~/gsn_lab/bin/jetson_lab.sh"), "autoup"])
    clockab_config_cmd: list = field(default_factory=lambda: ["bash", os.path.expanduser("~/gsn_lab/bin/jetson_lab.sh"), "autoclockab"])
    clockab_cmd: list = field(default_factory=lambda: ["bash", os.path.expanduser("~/gsn_lab/bin/jetson_lab.sh"), "clockab_run", "6"])
    calibrate_cmd: list = field(default_factory=lambda: [sys.executable, os.path.expanduser("~/gsn_lab/repo/scripts/calib/targetless/calibrate.py")])
    latency_cmd: list = field(default_factory=lambda: [sys.executable, os.path.expanduser("~/gsn_lab/repo/scripts/calib/targetless/latency_split.py")])
    evaluate_cmd: list = field(default_factory=list)      # optional external evaluator; default summarises calibrate
    commit: str = "unknown"
    camera_topic: str = "/camera/front/image_raw"
    depth_topic: str = "/camera/front/lidar_depth"
    cloud_topic: str = "/go2/lidar/points"
    odom_topic: str = "/odom"
    sport_topics: list = field(default_factory=lambda: ["/utlidar/robot_odom", "/utlidar/cloud_deskewed"])
    min_soc_start: float = 30.0       # mosaic-go2 lab preflight default
    min_soc_motion: float = 20.0
    max_motor_c: float = 70.0         # mosaic-go2 preflight_rules.MAX_MOTOR_C
    require_battery: bool = False     # Unknown battery (no unitree_go LowState) is a WARN unless set
    min_disk_gb: float = 5.0
    rate_window_s: float = 3.0
    capture_retries: int = 2
    clear_hold_s: float = 5.0         # a safety stop must read clear this long before motion resumes
    pause_budget_s: float = 1800.0    # total PAUSED_SAFETY time per session before motion stages give up
    geofence_m: float = P.GEOFENCE_M
    obstacle_z: list = field(default_factory=lambda: [0.15, 1.2])   # obstacle band, odom frame (ground ~0)
    base_height_m: float = 0.30
    settle_s: float = 1.0             # still time before a static segment and around a latency turn
    enable_late_stages: bool = False
    motion: str = "dry"               # live | dry: dry_run:=true|false for the bridge; run_lab.sh autonomous => live
    result_cancel_s: float = RESULT_CANCEL_S
    result_release_s: float = RESULT_RELEASE_S
    result_margin_s: float = RESULT_MARGIN_S
    busy_wait_s: float = 60.0         # after "no result": wait for primitive_status busy=false before anything else
    bound_wait_s: float = 10.0        # before a request: server bound to this session with a fresh heartbeat
    tool_timeout_s: float = 3600.0
    poll_s: float = 0.05

    @classmethod
    def load(cls, path: str | None, **over) -> "Config":
        d = {}
        if path:
            with open(path) as f:
                d = json.load(f)
        d.update({k: v for k, v in over.items() if v is not None})
        return cls(**d)


class SafetyPause(Exception):
    """Motion ended by e-stop / guardian / shield / lease loss / no result: go to PAUSED_SAFETY."""


class StageFailed(Exception):
    pass


def vp_from_dict(d: dict) -> P.Viewpoint:
    """A split.json row as a Viewpoint; rows written before a field existed get its default."""
    keys = P.Viewpoint.__dataclass_fields__.keys()
    return P.Viewpoint(**{k: d[k] for k in keys if k in d})


class SweptBlocked(Exception):
    """The live map has returns inside the body's swept area for the next request: it is never sent."""


class MotionRefused(Exception):
    """The server refused a request (limits, geofence, busy): the robot did not move."""


class ObstacleBlocked(MotionRefused):
    """Go2Robot's own pre-motion clearance check refused it (`blocked: obstacle_*`): the robot did not move.

    Not a safety stop: repeating the identical request can only be refused again (first live session
    20261208T010332Z repeated one blocked turn 17 times). The caller backs away or gives up the target.
    """


def utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")


def write_json_atomic(path: str, obj) -> None:
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    dfd = os.open(os.path.dirname(path) or ".", os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


class Ledger:
    def __init__(self, path: str):
        self.path = path
        self.seq = 0
        if os.path.exists(path):
            with open(path) as f:
                self.seq = sum(1 for _ in f)

    def append(self, _kind: str, **data) -> dict:
        self.seq += 1
        rec = {"seq": self.seq, "t": utc(), "kind": _kind, **data}
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return rec


def parse_stages(spec: str | None) -> list[int]:
    if not spec:
        return list(range(0, 8))
    out: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    bad = [s for s in out if s not in STAGES]
    if bad:
        raise ValueError(f"unknown stages {bad}")
    return sorted(set(out))


class Runner:
    def __init__(self, sdir: str, cfg: Config, transport, probe=None, bringup=None):
        self.sdir, self.cfg, self.tx = sdir, cfg, transport
        self.probe = probe or SystemProbe()
        self.bringup = bringup or ProcBringup(self)
        os.makedirs(sdir, exist_ok=True)
        for d in ("capture", "results", "logs", "pids"):
            os.makedirs(os.path.join(sdir, d), exist_ok=True)
        self.ledger = Ledger(os.path.join(sdir, "ledger.jsonl"))
        self.spath = os.path.join(sdir, "session.json")
        self.last_tick = time.monotonic()
        self.s: dict = {}
        self.req_n = 0

    # ---------------------------------------------------------------- state
    def save(self) -> None:
        self.s["updated"] = utc()
        write_json_atomic(self.spath, self.s)

    def stage(self, n: int) -> dict:
        return self.s["stages"][str(n)]

    def tick(self, dt: float = 0.0) -> None:
        t_end = time.monotonic() + dt
        while True:
            self.last_tick = time.monotonic()
            left = t_end - self.last_tick
            if left <= 0:
                return
            time.sleep(min(self.cfg.poll_s, left))

    def compute(self, fn):
        """Run CPU work (planning, scoring) off the main loop so the gated heartbeat keeps ticking."""
        import concurrent.futures as cf
        with cf.ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(fn)
            while not fut.done():
                self.tick(0.05)
            return fut.result()

    def new_session(self, sid: str, stages: list[int], dry_run: bool) -> None:
        self.s = {"v": 1, "session": sid, "created": utc(), "state": "RUNNING", "dry_run": dry_run,
                  "stages_selected": stages, "origin": None, "last_pose_odom": None, "pause_used_s": 0.0,
                  "safety_locked": False, "needs_stand": False, "resumes": 0,
                  "motion": self.cfg.motion, "translation_locked": None, "area": 0,
                  "stages": {str(n): {"name": STAGES[n][0], "status": "pending", "attempts": 0, "motions": 0,
                                      "wall_s": 0.0, "steps": {}, "running_step": None, "reason": None}
                             for n in STAGES}}
        self.save()
        self.ledger.append("session_start", session=sid, stages=stages, dry_run=dry_run,
                           config=asdict(self.cfg), commit=self.cfg.commit)

    def load_session(self) -> None:
        with open(self.spath) as f:
            self.s = json.load(f)
        self.s["resumes"] = self.s.get("resumes", 0) + 1
        for n, st in self.s["stages"].items():
            if st.get("running_step"):
                self.ledger.append("step_repeat", stage=int(n), step=st["running_step"],
                                   why="runner died while the step was running; it is repeated, not assumed done")
        self.ledger.append("session_resume", resumes=self.s["resumes"], state=self.s["state"])
        self.save()

    # ---------------------------------------------------------------- frames
    def to_origin(self, p):
        o = self.s["origin"]
        dx, dy = p[0] - o[0], p[1] - o[1]
        c, s = math.cos(-o[2]), math.sin(-o[2])
        return (c * dx - s * dy, s * dx + c * dy, P.wrap(p[2] - o[2]))

    def to_odom(self, p):
        o = self.s["origin"]
        c, s = math.cos(o[2]), math.sin(o[2])
        return (o[0] + c * p[0] - s * p[1], o[1] + s * p[0] + c * p[1], P.wrap(p[2] + o[2]))

    def pose_now(self, timeout: float = 15.0):
        # 15 s, not 3: right after a (re)start the /odom subscription can take several seconds of DDS
        # discovery; a 3 s wait failed stage 4 on resume in session 20261208T010332Z with odometry at 39 Hz.
        t_end = time.monotonic() + timeout
        while time.monotonic() < t_end:
            p = self.tx.pose()
            if p is not None:
                return p
            self.tick(0.05)
        raise StageFailed("no odometry (/odom) within %.0f s" % timeout)

    def establish_origin(self) -> None:
        """Bringup and every resume: set (first time) or keep the origin, publish it for the server's geofence.

        The origin never moves. If odometry jumped or was reset while the runner was away, translations are
        refused for the rest of the session (turns and static stages go on); that is ledgered."""
        p = self.pose_now()
        if self.s.get("origin") is None:
            self.s["origin"] = list(p)
            self.ledger.append("origin", origin_odom=list(p), why="session start pose = geofence origin")
        else:
            self.check_odom_jump("resume", p)
            self.ledger.append("origin_kept", origin_odom=self.s["origin"], now=list(p))
        self.s["last_pose_odom"] = list(p)
        self.save()
        self.publish_origin()

    def publish_origin(self) -> None:
        o = self.s["origin"]
        msg = {"v": 1, "session": self.s["session"], "x": o[0], "y": o[1], "yaw": o[2]}
        self.tx.publish_origin(msg)
        self.ledger.append("geofence_origin_published", **msg)

    def check_odom_jump(self, where: str, p=None) -> bool:
        """Robot still since the last pose: a change > 0.3 m / 0.3 rad is an odometry jump or reset."""
        st = self.tx.primitive_status() or {}
        disc = (st.get("geofence") or {}).get("discontinuity")
        if disc and not self.s.get("translation_locked"):   # seen by the server during a primitive
            self.s["translation_locked"] = f"server odometry discontinuity at {where}: {disc}"
            self.save()
            self.ledger.append("odom_jump", where=where, source="primitive_server", detail=disc,
                               origin_kept=self.s.get("origin"),
                               why="origin NOT moved; translations refused for the rest of the session")
        last = self.s.get("last_pose_odom")
        p = p if p is not None else self.tx.pose()
        if last is None or p is None:
            return False
        dxy = math.hypot(p[0] - last[0], p[1] - last[1])
        dyaw = abs(P.wrap(p[2] - last[2]))
        if dxy <= ODOM_JUMP_M and dyaw <= ODOM_JUMP_RAD:
            return False
        reason = (f"odometry jump/reset at {where}: {dxy:.2f} m, {dyaw:.2f} rad while still "
                  f"(last {[round(x, 3) for x in last]}, now {[round(x, 3) for x in p]})")
        if not self.s.get("translation_locked"):
            self.s["translation_locked"] = reason
            self.save()
            self.ledger.append("odom_jump", where=where, last_pose=last, now=list(p), origin_kept=self.s["origin"],
                               why="origin NOT moved; translations refused for the rest of the session")
        self.s["last_pose_odom"] = list(p)
        self.save()
        return True

    # ---------------------------------------------------------------- safety
    def safety_clear(self) -> bool:
        b = self.tx.bridge()
        g = self.tx.guardian()
        if b is None:
            return False
        if b.get("estopped") is not False or b.get("inhibited") is True:
            return False
        if b.get("rearm_required") is not False or b.get("estop_latched") is not False:
            return False
        st = self.tx.primitive_status()
        if st is not None:
            for k in ("estopped", "rearm_required", "estop_latched"):
                if st.get(k) is True or (isinstance(st.get("bridge"), dict) and st["bridge"].get(k) is True):
                    return False
        if g is not None and str(g.get("state", "")).upper() in ("FIRED", "TRIPPED"):
            return False
        return True

    def pause(self, reason: str) -> None:
        """PAUSED_SAFETY: no motion request until the stop reads clear for clear_hold_s. Never clears it."""
        self.s["state"] = "PAUSED_SAFETY"
        self.s["paused_reason"] = reason
        self.s["needs_stand"] = True
        self.save()
        self.ledger.append("paused_safety", reason=reason)
        t0 = time.monotonic()
        used0 = self.s.get("pause_used_s", 0.0)
        since = None
        while True:
            self.tick(0.2)
            now = time.monotonic()
            if self.safety_clear():
                since = since or now
                if now - since >= self.cfg.clear_hold_s:
                    break
            else:
                since = None
            if used0 + (now - t0) > self.cfg.pause_budget_s:
                self.s["pause_used_s"] = used0 + (now - t0)
                self.s["safety_locked"] = True
                self.save()
                self.ledger.append("safety_locked", reason=reason, waited_s=round(now - t0, 1),
                                   why="safety stop not cleared within the pause budget; no more motion this session")
                raise StageFailed(f"safety stop not cleared ({reason})")
        self.s["pause_used_s"] = used0 + (time.monotonic() - t0)
        self.s["state"] = "RUNNING"
        self.s["paused_reason"] = None
        self.save()
        self.ledger.append("safety_cleared", waited_s=round(time.monotonic() - t0, 1))

    # ---------------------------------------------------------------- motion
    def motion(self, st_n: int, step: str, kind: str, args: dict | None = None) -> dict:
        args = args or {}
        st = self.stage(st_n)
        if self.s.get("safety_locked"):
            raise StageFailed("motion locked: an earlier safety stop never cleared")
        if self.s.get("state") == "PAUSED_SAFETY":
            self.pause(self.s.get("paused_reason") or "paused at resume")
        if not self.safety_clear() and self.tx.bridge() is not None:
            raise SafetyPause("bridge reports e-stop/inhibit before the request")
        low = self.tx.lowstate()
        if low.get("soc") is not None and low["soc"] < self.cfg.min_soc_motion:
            raise StageFailed(f"battery {low['soc']} % below the motion floor {self.cfg.min_soc_motion} %")
        if low.get("motor_max_c") is not None and low["motor_max_c"] > self.cfg.max_motor_c:
            raise StageFailed(f"motor temperature {low['motor_max_c']} C above {self.cfg.max_motor_c} C")
        if self.cfg.require_battery and low.get("soc") is None:
            raise StageFailed("battery unknown and require_battery is set")
        self.check_odom_jump(f"stage {st_n} step {step}")
        if kind in ("walk", "backup", "nav_goal") and self.s.get("translation_locked"):
            raise StageFailed(f"translation refused: {self.s['translation_locked']}")
        self.wait_not_busy(f"before {kind}")
        self.wait_server_bound(f"before {kind}")
        if self.s.get("needs_stand") and kind != "stand":
            self.s["needs_stand"] = False
            self.save()
            self.motion(st_n, step, "stand")
        if st["motions"] >= self.motion_budget(st_n):
            raise StageFailed(f"motion budget {self.motion_budget(st_n)} used up")
        if kind == "walk" and self.s.get("origin") is not None:   # local geofence check before the server's
            x, y, yaw = self.to_origin(self.pose_now())
            ex, ey, _ = P.predicted_end((x, y, yaw), [{"kind": kind, "args": args}])
            if not P.inside_geofence(ex, ey, self.cfg.geofence_m):
                raise MotionRefused(f"walk would end {math.hypot(ex, ey):.2f} m from origin (> {self.cfg.geofence_m})")
        self.req_n += 1
        rid = f"s{st_n}-{step}-{self.s['session'][-7:]}-{self.s['resumes']}-{self.req_n}"
        deadline = {"turn": 4 + 8 * abs(args.get("rad", 0)), "walk": 6 + 10 * args.get("m", 0),
                    "backup": 6 + 10 * args.get("m", 0), "hold": args.get("s", 0) + 5}.get(kind, 12)
        req = {"v": 1, "id": rid, "kind": kind, "args": args, "deadline_s": round(deadline, 1)}
        st["motions"] += 1
        self.save()
        self.ledger.append("motion_request", stage=st_n, step=step, req=req)
        self.tx.send(req)
        wait_s = deadline + self.cfg.result_cancel_s + self.cfg.result_release_s + self.cfg.result_margin_s
        t_end = time.monotonic() + wait_s
        res = None
        while time.monotonic() < t_end:
            res = self.tx.result(rid)
            if res is not None:
                break
            self.tick(self.cfg.poll_s)
        self.ledger.append("motion_result", stage=st_n, step=step, id=rid, result=res)
        p = self.tx.pose()
        if p is not None:
            self.s["last_pose_odom"] = list(p)
            self.save()
        if res is None:
            self.ledger.append("no_result", id=rid, waited_s=round(wait_s, 1))
            self.wait_not_busy(f"no result for {rid}")
            raise SafetyPause(f"no result for {rid} within {wait_s:.0f} s")
        if not res.get("ok"):
            reason = str(res.get("reason", ""))
            # Go2Robot's pre-motion clearance refusal, or the shield's obstacle stop (the robot stopped short
            # of an obstacle; no e-stop, the shield clears by itself): repeating the same leg meets the same
            # obstacle, so the caller backs away once or gives the target up. E-stop/guardian/lease still pause.
            if re.match(r"blocked: obstacle|shield_obstacle_stop: obstacle", reason):
                raise ObstacleBlocked(reason)
            if SAFETY_REFUSAL.search(reason) and not re.search(r"estop|e-stop|guardian|shield|lease", reason, re.I):
                raise MotionRefused(reason)
            raise SafetyPause(reason or "primitive failed without a reason")
        return res

    def motion_budget(self, st_n: int) -> int:
        return int(self.stage(st_n).get("motion_budget") or STAGES[st_n][3]["motions"])

    def wait_not_busy(self, why: str) -> None:
        """Never send while the server still runs a primitive (a lost result, a runner restarted mid-primitive)."""
        t_end = time.monotonic() + self.cfg.busy_wait_s
        logged = False
        while True:
            st = self.tx.primitive_status()
            if st is None or not st.get("busy"):
                return
            if not logged:
                self.ledger.append("server_busy_wait", why=why, active_id=st.get("active_id"))
                logged = True
            if time.monotonic() > t_end:
                raise SafetyPause(f"primitive_server still busy with {st.get('active_id')} after {self.cfg.busy_wait_s:.0f} s")
            self.tick(0.2)

    def wait_server_bound(self, why: str) -> None:
        """Never send before the server holds THIS session's origin and a fresh heartbeat from it.

        An origin message rebinds the server's heartbeat and resets it; a request sent in the next few
        tens of ms is rejected `heartbeat_stale` (first live session 20261208T005800Z). The server's
        status is the only authority; without a status topic (fakes), nothing to wait for.
        """
        t_end = time.monotonic() + self.cfg.bound_wait_s
        logged = False
        while True:
            st = self.tx.primitive_status()
            if st is None or "heartbeat_age_s" not in st:   # no status topic, or a status without heartbeat info
                return
            age = st.get("heartbeat_age_s")
            gf = st.get("geofence") or {}
            ok = (st.get("session") == self.s["session"] and st.get("session_bound") is not False
                  and age is not None and age < 1.0
                  and (gf.get("session") in (None, self.s["session"])))
            if ok and not getattr(self, "_results_matched", False):
                # The server's result publisher must have discovered this process's subscription, or the
                # first result after a (re)start is lost (session 20261208T010332Z: the clockab sit result
                # was published 3.4 s after the request and never received). Graph discovery of the
                # publisher plus a settle covers the reverse match.
                if self.tx.publisher_count(T.RESULT_TOPIC) >= 1:
                    self.tick(2.0)
                    self._results_matched = True
                else:
                    ok = False
            if ok:
                return
            if not logged:
                self.ledger.append("server_bound_wait", why=why, session=st.get("session"),
                                   heartbeat_age_s=age, geofence_session=gf.get("session"))
                logged = True
            if time.monotonic() > t_end:
                raise StageFailed(f"primitive_server not bound to session {self.s['session']} with a fresh heartbeat "
                                  f"after {self.cfg.bound_wait_s:.0f} s (session {st.get('session')}, age {age})")
            self.tick(0.1)

    def add_motion_budget(self, st_n: int, vps: list) -> None:
        """Derive the stage's motion budget from the planned legs (chained through the round), capped."""
        pose = (0.0, 0.0, 0.0)
        if self.s.get("origin") is not None and self.tx.pose() is not None:
            pose = self.to_origin(self.tx.pose())
        legs = 0
        obst = self.obstacles()
        for d in vps:
            vp = vp_from_dict(d)
            reqs = P.legs_to(pose, vp, obst)
            legs += len(reqs)
            pose = P.predicted_end(pose, reqs)
        st = self.stage(st_n)
        derived = math.ceil(LEG_FACTOR * legs) + PER_VIEW_EXTRA * len(vps)
        base = st.get("motion_budget") or 0
        new = min(MOTION_CEILING.get(st_n, 10 ** 6), base + derived)
        st["motion_budget"] = new
        self.save()
        self.ledger.append("motion_budget", stage=st_n, planned_legs=legs, viewpoints=len(vps), derived=derived,
                           budget=new, ceiling=MOTION_CEILING.get(st_n))

    # ---------------------------------------------------------------- live map of the current area
    def _map_paths(self):
        d = os.path.join(self.sdir, "results", "map")
        os.makedirs(d, exist_ok=True)
        a = self.s.get("area", 0)
        return os.path.join(d, f"area{a}_obstacles.npy"), os.path.join(d, f"area{a}_scans.json")

    def map_obstacles(self) -> np.ndarray:
        """Survey obstacles of the current area fused with every later observation (viewpoint and transit
        clouds, server clearance refusals): what routes are validated against."""
        po, _ = self._map_paths()
        live = np.load(po) if os.path.exists(po) else np.zeros((0, 2))
        base = self.obstacles()
        return P.obstacle_set(np.concatenate([base, live])) if len(live) else base

    def map_scans(self) -> list:
        _, ps = self._map_paths()
        return json.load(open(ps)) if os.path.exists(ps) else []

    def map_add(self, xy: np.ndarray, scan_at=None, why: str = "") -> None:
        """Add fresh obstacle points (origin frame); with scan_at=(x, y) also record the polar free range seen
        from there, which extends the observed (known-free) space."""
        if len(xy) == 0 and scan_at is None:
            return
        po, ps = self._map_paths()
        old = np.load(po) if os.path.exists(po) else np.zeros((0, 2))
        new = P.obstacle_set(np.concatenate([old, np.asarray(xy, float).reshape(-1, 2)]))
        np.save(po, new.astype(np.float32))
        if scan_at is not None:
            rel = np.asarray(xy, float).reshape(-1, 2) - np.array(scan_at[:2])
            scans = self.map_scans()
            scans.append([float(scan_at[0]), float(scan_at[1]), P.scan_from_cloud(rel).tolist()])
            write_json_atomic(ps, scans)
        self.ledger.append("map_update", area=self.s.get("area", 0), points=int(len(xy)), total=int(len(new)),
                           scan=None if scan_at is None else [round(scan_at[0], 3), round(scan_at[1], 3)], why=why)

    def map_add_segment(self, segment: str, pose_odom, why: str) -> None:
        seg = os.path.join(self.sdir, "capture", segment)
        try:
            xy = self.compute(lambda: self.cloud_xy_origin(seg, pose_odom))
        except Exception as e:  # noqa: BLE001 - a bad cloud file must not stop the stage; the map stays as it was
            self.ledger.append("map_update_failed", segment=segment, error=str(e)[:200])
            return
        here = self.to_origin(pose_odom)
        self.map_add(xy, scan_at=here[:2], why=why)

    def map_add_refusal(self, reason: str) -> None:
        p = P.parse_blocked_point(reason)
        if p is None:
            return
        x, y, yaw = self.to_origin(self.pose_now())
        c, s = math.cos(yaw), math.sin(yaw)
        gx, gy = x + c * p[0] - s * p[1], y + s * p[0] + c * p[1]
        pts = np.array([[gx + dx, gy + dy] for dx in (-0.05, 0, 0.05) for dy in (-0.05, 0, 0.05)])
        self.map_add(pts, why=f"server refusal: {reason[:120]}")

    def guarded_motion(self, st_n: int, step: str, req: dict) -> dict:
        """Swept-footprint check against the live map (survey + fresh observations), then the request. The
        relaxed start-zone clearance of the route search never bypasses this check."""
        pose = self.to_origin(self.pose_now())
        hits = P.swept_collision(self.map_obstacles(), pose, req)
        if hits:
            self.ledger.append("swept_refused", step=step, req=req, pose_origin=[round(v, 3) for v in pose], points=hits)
            raise SweptBlocked(f"{hits} mapped returns inside the swept footprint of {req['kind']} {req['args']}")
        return self.motion(st_n, step, req["kind"], req["args"])

    def trav_from(self, pose_origin) -> P.Traversability:
        """Footprint-aware traversability of the current area (live map, unknown space not traversable),
        route search started at `pose_origin`."""
        ranges = np.array(self.survey()["ranges"])
        scans = [(s[0], s[1], s[2]) for s in self.map_scans()]
        return P.Traversability(self.map_obstacles(), ranges, start=pose_origin[:2],
                                geofence_m=self.cfg.geofence_m, scans=scans)

    def go_to(self, st_n: int, step: str, vp: P.Viewpoint) -> None:
        """Route from the measured pose through the live map, revalidated before every leg set; a clearance
        refusal or shield stop adds the reported return to the map, backs away once, and replans."""
        for attempt in range(4):   # re-plan from the measured pose after each leg set (odometry-checked walks drift)
            here = self.to_origin(self.pose_now())
            trav = self.compute(lambda: self.trav_from(here))
            if math.hypot(vp.x - here[0], vp.y - here[1]) >= P.ARRIVE_M and trav.route(vp.x, vp.y) is None:
                raise MotionRefused(f"{vp.id}: no route through observed free space from the current pose")
            reqs = P.legs_to(here, vp, None, trav=trav)
            if not reqs:
                return
            if attempt:
                self.ledger.append("route_replanned", viewpoint=vp.id, attempt=attempt, legs=len(reqs))
            swept_blocked = False
            for r in reqs:
                try:
                    res = self.guarded_motion(st_n, step, r)
                    if (r["kind"] == "walk" and res.get("reason") == "wall_stop"
                            and float(res.get("walked_m") or 0.0) < 0.05):
                        raise ObstacleBlocked(f"wall_stop: walk toward {vp.id} did not move")
                except ObstacleBlocked as e:
                    self.map_add_refusal(str(e))
                    if self.s.get("translation_locked"):
                        raise MotionRefused(f"{vp.id}: {e} (translations locked)") from e
                    if getattr(self, "_backed_off", None) != (step, vp.id):
                        self._backed_off = (step, vp.id)
                        self.ledger.append("obstacle_backoff", step=step, viewpoint=vp.id, reason=str(e))
                        try:
                            self.motion(st_n, step, "backup", {"m": 0.3})   # qualified backup, its own rear checks
                        except ObstacleBlocked as e2:
                            self.map_add_refusal(str(e2))
                    break                                            # re-plan from the new pose and map
                except SweptBlocked as e:
                    if swept_blocked or attempt:
                        raise MotionRefused(f"{vp.id}: {e}") from e
                    swept_blocked = True
                    break
        here = self.to_origin(self.pose_now())
        rest = P.legs_to(here, vp, None, trav=self.trav_from(here))
        if any(r["kind"] == "walk" for r in rest):
            raise MotionRefused(f"could not reach {vp.id} within 4 leg sets")

    def turn_to(self, st_n: int, step: str, yaw_origin: float) -> None:
        for _ in range(3):
            cur = self.to_origin(self.pose_now())[2]
            chunks = P.turn_chunks(yaw_origin - cur)
            if not chunks:
                return
            for c in chunks:
                self.motion(st_n, step, "turn", {"rad": P.q4(c)})

    # ---------------------------------------------------------------- steps and captures
    def step(self, st_n: int, sid: str, fn):
        st = self.stage(st_n)
        if sid in st["steps"]:
            return st["steps"][sid]
        b = STAGES[st_n][3]
        if st["wall_s"] + (time.monotonic() - self._stage_t0) > b["wall_s"]:
            raise StageFailed(f"wall-time budget {b['wall_s']} s used up")
        while True:
            st["running_step"] = sid
            self.save()
            try:
                out = fn()
                break
            except SafetyPause as e:
                self.ledger.append("step_interrupted", stage=st_n, step=sid, reason=str(e))
                self.pause(str(e))
                self.ledger.append("step_repeat", stage=st_n, step=sid, why="after safety stop cleared")
        st["steps"][sid] = out
        st["running_step"] = None
        self.save()
        self.ledger.append("step_done", stage=st_n, step=sid, result=out)
        return out

    def run_file(self, name: str) -> str:
        """intrinsics / extrinsics / latency_s as written by `jetson_lab.sh autoup` into the session folder."""
        v = getattr(self.cfg, name, "") or ""
        p = os.path.join(self.sdir, name)
        if not v and os.path.exists(p):
            with open(p) as f:
                v = f.read().strip()
        return v

    def rec_extra(self, kind: str) -> list[str]:
        ex = list(self.cfg.recorder_extra)
        for name, flag in (("intrinsics", "--intrinsics"), ("extrinsics", "--extrinsics"), ("latency_s", "--latency-s")):
            v = self.run_file(name)
            if v:
                ex += [flag, v]
        if kind == "yaw":
            ex += ["--no-clouds"]
        return ex

    def capture_static(self, st_n: int, name: str) -> dict:
        """One static segment (robot still, 4 s) with validity checks and retries within budget."""
        seg_dir = os.path.join(self.sdir, "capture", S.folder("scene", name))
        last = None
        for attempt in range(self.cfg.capture_retries + 1):
            aside = S.set_aside(seg_dir)
            if aside:
                self.ledger.append("segment_set_aside", stage=st_n, segment=os.path.basename(seg_dir), to=os.path.basename(aside))
            self.tick(self.cfg.settle_s)
            rec = S.start(self.cfg.recorder, os.path.join(self.sdir, "capture"), "scene", name, P.STATIC_SECONDS,
                          self.rec_extra("scene"), os.path.join(self.sdir, "logs"))
            rc = S.wait(rec, P.STATIC_SECONDS + 30, self.tick)
            if rc is None:
                rec.stop()
            v = S.validate(seg_dir, "static")
            v.update({"segment": os.path.basename(seg_dir), "attempt": attempt, "recorder_rc": rc})
            self.ledger.append("segment", stage=st_n, seg_kind="static", **v)
            last = v
            if v["ok"]:
                return v
        return last

    def capture_moving(self, st_n: int, segment: str, name: str, motion_fn, kind: str = "moving") -> dict:
        seg_dir = os.path.join(self.sdir, "capture", S.folder(segment, name))
        aside = S.set_aside(seg_dir)
        if aside:
            self.ledger.append("segment_set_aside", stage=st_n, segment=os.path.basename(seg_dir), to=os.path.basename(aside))
        rec = S.start(self.cfg.recorder, os.path.join(self.sdir, "capture"), segment, name, 300,
                      self.rec_extra(segment), os.path.join(self.sdir, "logs"))
        if not S.wait_ready(rec, 20.0, self.tick):
            rec.stop()
            v = {"ok": False, "reasons": ["recorder never became ready"], "segment": os.path.basename(seg_dir)}
            self.ledger.append("segment", stage=st_n, seg_kind=kind, **v)
            return v
        self.tick(self.cfg.settle_s)   # recorder subscribed, robot still before the motion
        try:
            out = motion_fn()
        except BaseException:
            rec.stop()
            raise
        self.tick(self.cfg.settle_s)
        rc = rec.stop()
        v = S.validate(seg_dir, kind)
        v.update({"segment": os.path.basename(seg_dir), "recorder_rc": rc, "motion": out})
        self.ledger.append("segment", stage=st_n, seg_kind=kind, **v)
        return v

    def run_tool(self, st_n: int, name: str, cmd: list[str], env_extra: dict | None = None) -> int:
        log = os.path.join(self.sdir, "logs", f"{name}.log")
        env = dict(os.environ, GSN_RUN=self.sdir, **(env_extra or {}))
        self.ledger.append("tool_start", stage=st_n, tool=name, cmd=cmd)
        with open(log, "ab") as lf:
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                                 start_new_session=True)
            t_end = time.monotonic() + self.cfg.tool_timeout_s
            while p.poll() is None and time.monotonic() < t_end:
                self.tick(0.2)
            if p.poll() is None:
                p.kill()
                p.wait()
                self.ledger.append("tool_end", stage=st_n, tool=name, rc=None, why="timeout")
                return -1
        self.ledger.append("tool_end", stage=st_n, tool=name, rc=p.returncode)
        return p.returncode

    # ---------------------------------------------------------------- split.json
    def split(self) -> dict:
        path = os.path.join(self.sdir, "split.json")
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
        return {"rule": "viewpoints ordered by planning time; every third is heldout, starting with the second; "
                        "latency: odd turns fit, even turns heldout; moving segments R1 only, never held-out scoring",
                "viewpoints": [], "latency": {"sequences": [], "active_sequence": None}}

    def write_split(self, new: dict) -> None:
        """Never changes an existing assignment: refuses to write if one would change."""
        old = {v["id"]: v["split"] for v in self.split()["viewpoints"]}
        for v in new["viewpoints"]:
            if v["id"] in old and old[v["id"]] != v["split"]:
                raise RuntimeError(f"split of {v['id']} would change {old[v['id']]} -> {v['split']}")
        write_json_atomic(os.path.join(self.sdir, "split.json"), new)

    def add_viewpoints(self, vps: list[P.Viewpoint]) -> None:
        sp = self.split()
        known = {v["id"] for v in sp["viewpoints"]}
        for vp in vps:
            if vp.id in known:
                continue
            d = vp.to_dict()
            d.update({"planned_utc": utc(), "static_segment": S.folder("scene", vp.id),
                      "moving_segment": S.folder("scene", f"move_{vp.id}"), "valid": None})
            sp["viewpoints"].append(d)
        self.write_split(sp)
        for vp in vps:
            self.ledger.append("split_assigned", viewpoint=vp.id, index=vp.index, split=vp.split, round=vp.round,
                               pose_origin=[vp.x, vp.y, vp.yaw], aim=vp.aim)

    def mark_viewpoint(self, vid: str, valid: bool, pose=None) -> None:
        sp = self.split()
        for v in sp["viewpoints"]:
            if v["id"] == vid:
                v["valid"] = valid
                if pose is not None:
                    v["measured_pose_origin"] = [round(x, 4) for x in pose]
        self.write_split(sp)

    def viewpoints(self) -> list[P.Viewpoint]:
        return [vp_from_dict(v) for v in self.split()["viewpoints"]]

    # ---------------------------------------------------------------- survey data for planning
    def survey(self) -> dict:
        path = os.path.join(self.sdir, "results", "survey", "survey.json")
        with open(path) as f:
            return json.load(f)

    def obstacles(self) -> np.ndarray:
        p = os.path.join(self.sdir, "results", "survey", "obstacles_xy.npy")
        return np.load(p) if os.path.exists(p) else np.zeros((0, 2))

    def cloud_xy_origin(self, seg_dir: str, pose_odom) -> np.ndarray:
        _, cloud = S.load_static(seg_dir)
        if len(cloud) == 0:
            return np.zeros((0, 2))
        frame = "odom"
        rows = S._read_csv(os.path.join(seg_dir, "clouds.csv"))
        if rows and len(rows[0]) > 2:
            frame = rows[0][2]
        z0, z1 = self.cfg.obstacle_z
        if frame != "odom":   # base frame: lift by base height, then base -> odom with the still pose
            zb = cloud[:, 2] + self.cfg.base_height_m
            keep = (zb >= z0) & (zb <= z1)
            c, s = math.cos(pose_odom[2]), math.sin(pose_odom[2])
            xy = np.column_stack([pose_odom[0] + c * cloud[keep, 0] - s * cloud[keep, 1],
                                  pose_odom[1] + s * cloud[keep, 0] + c * cloud[keep, 1]])
        else:
            keep = (cloud[:, 2] >= z0) & (cloud[:, 2] <= z1)
            xy = cloud[keep, :2]
        o = self.s["origin"]
        d = xy - np.array(o[:2])
        c, s = math.cos(-o[2]), math.sin(-o[2])
        return np.column_stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]])

    # ================================================================ stages
    def st0_preflight(self, n: int) -> str:
        checks = self.step(n, "checks", self.preflight_checks)
        os.makedirs(os.path.join(self.sdir, "results", "preflight"), exist_ok=True)
        write_json_atomic(os.path.join(self.sdir, "results", "preflight", "report.json"), checks)
        fails = [c for c in checks if c["result"] == "FAIL"]
        if fails:
            raise StageFailed("; ".join(f"{c['check']}: {c['detail']}" for c in fails))
        return "preflight ok"

    def preflight_checks(self) -> list[dict]:
        out = []

        def put(name, ok, detail, level="FAIL"):
            out.append({"check": name, "result": "PASS" if ok is True else (level if ok is False else "UNKNOWN"),
                        "detail": detail})
        now = self.probe.unix_time()
        put("clock", now >= CLOCK_MIN_UNIX, f"unix {now:.0f} (needs >= 2026-01-01; run_lab.sh sets it)")
        free = self.probe.disk_free_gb(self.sdir)
        put("disk", free >= self.cfg.min_disk_gb, f"{free:.1f} GB free (min {self.cfg.min_disk_gb})")
        cmds = [c for c in self.probe.cmdlines() if "autolab_runner" not in c]
        groot = [c[:120] for c in cmds if any(p in c for p in GROOT_PATTERNS)]
        put("no GROOT/MOSAIC orchestration", not groot,
            "none running" if not groot else f"refusing to start, never stopping them: {groot}")
        ours = self.our_cmdlines()
        relay2 = [c[:120] for c in cmds if SECOND_RELAY_RE.search(c) and c not in ours]
        put("single relay", not relay2, "no go2_localization relay" if not relay2 else
            f"go2_localization relay running (autonomous mode uses the MOSAIC relay only): {relay2}")
        g = self.tx.guardian()
        if g is None:
            put("no lease holder", True, "no /mosaic/guardian/status (no guardian running)")
        else:
            bound = (g.get("bound_token") is not None) or str(g.get("state", "UNBOUND")).upper() != "UNBOUND"
            ours = self.bringup.ours_alive()
            put("no lease holder", (not bound) or ours,
                f"guardian state={g.get('state')} bound_token={g.get('bound_token')}" + (" (our own safety stack)" if bound and ours else ""))
        rates = self.tx.topic_rates(self.cfg.sport_topics, self.cfg.rate_window_s)
        put("sport service on", all(r >= 1.0 for r in rates.values()),
            ", ".join(f"{t} {r:.1f} Hz" for t, r in rates.items()) + ("" if all(r >= 1.0 for r in rates.values())
                                                                      else " (sport service off: switch it on with the app/remote)"))
        low = self.tx.lowstate()
        soc, mc = low.get("soc"), low.get("motor_max_c")
        if soc is None:
            put("battery", False if self.cfg.require_battery else None,
                "Unknown: no /lowstate bms_state.soc " + ("(unitree_go messages not importable)" if not low.get("available") else "(no message)"))
        else:
            put("battery", soc >= self.cfg.min_soc_start, f"soc {soc:.0f} % (start floor {self.cfg.min_soc_start:g} %)")
        put("motor temperature", None if mc is None else mc <= self.cfg.max_motor_c,
            "Unknown" if mc is None else f"max {mc:.0f} C (limit {self.cfg.max_motor_c:g} C)")
        for c in out:
            self.ledger.append("preflight_check", **c)
        return out

    def our_cmdlines(self) -> set:
        """Command lines of processes in our own pidfile process groups (this session's pids/)."""
        groups = set()
        for f in (os.listdir(os.path.join(self.sdir, "pids")) if os.path.isdir(os.path.join(self.sdir, "pids")) else []):
            try:
                groups.add(int(open(os.path.join(self.sdir, "pids", f)).read().strip()))
            except (OSError, ValueError):
                continue
        return {c for pid, pgid, c in self.probe.procs() if pgid in groups or pid in groups}

    def verify_motion_mode(self, n: int) -> dict:
        """The bridge must REPORT the intended mode; the ledger records what it reports, not the intent."""
        want_dry = self.s.get("motion", self.cfg.motion) != "live"
        t_end = time.monotonic() + 15.0
        b = None
        while time.monotonic() < t_end:
            b = self.tx.bridge()
            if b is not None and "dry_run" in b:
                break
            self.tick(0.2)
        observed = None if b is None else b.get("dry_run")
        self.ledger.append("motion_mode", intended="dry" if want_dry else "live", observed_bridge_dry_run=observed)
        if observed is None:
            raise StageFailed("bridge_status reports no dry_run: cannot verify the motion mode")
        if bool(observed) != want_dry:
            raise StageFailed(f"bridge dry_run={observed} but the session asked for motion "
                              f"{'dry' if want_dry else 'live'}")
        return {"intended": "dry" if want_dry else "live", "observed_bridge_dry_run": observed}

    def st1_bringup(self, n: int) -> str:
        self.step(n, "start", lambda: self.bringup.start())
        h = self.step(n, "health", self.bringup.health)
        if not h["ok"]:
            self.stage(n)["steps"].pop("start", None)
            self.stage(n)["steps"].pop("health", None)
            raise StageFailed("bringup unhealthy: " + "; ".join(h["reasons"]))
        self.step(n, "motion_mode", lambda: self.verify_motion_mode(n))
        self.step(n, "origin", lambda: (self.establish_origin(), {"origin": self.s["origin"]})[1])
        self.step(n, "stand", lambda: self.motion(n, "stand", "stand"))
        return "bringup ok"

    def st2_survey(self, n: int) -> str:
        r = self.survey_pass(n, "")
        if r["valid_headings"] < P.N_HEADINGS - 2:
            raise StageFailed(f"only {r['valid_headings']} of {P.N_HEADINGS} survey headings valid")
        return f"{r['valid_headings']} headings" + (f" ({r['blocked']} blocked turns)" if r.get("blocked") else "")

    def escape_blocked_turn(self, n: int, step: str, reason: str) -> bool:
        """A survey turn refused by the pre-motion clearance check (an obstacle inside the turn sweep): move
        0.3 m away from the reported return (walk if it is behind, qualified backup if it is ahead), each move
        with its own server-side clearance check. Returns True if the robot moved."""
        m = re.search(r"bearing=(-?[0-9.]+)", reason)
        if m is None or self.s.get("translation_locked"):
            return False
        bearing = float(m.group(1))
        kind, args = ("walk", {"m": 0.3}) if abs(bearing) > 90 else ("backup", {"m": 0.3})
        self.ledger.append("survey_escape", step=step, bearing_deg=bearing, move=kind, reason=reason)
        p0 = self.pose_now()
        try:
            self.motion(n, f"{step}_escape", kind, args)
        except ObstacleBlocked as e:
            self.ledger.append("survey_escape_blocked", step=step, reason=str(e))
            return False
        p1 = self.pose_now()
        return math.hypot(p1[0] - p0[0], p1[1] - p0[1]) > 0.05

    def relocate(self, n: int, k: int) -> dict:
        """Stage 4 recovery (owner, 2026-12-08: the system adapts to wherever the GO2 starts): walk, through the
        qualified walk primitive, along a footprint-aware route to an alternative observation area (reachable,
        working clearance, RELOCATE_MAX_M at most, >= 1 m from every earlier area, inside SESSION_RADIUS_M of the
        first origin), then make the new pose the session origin (a planned move, ledgered; not an odometry
        correction). The caller resurveys and replans there."""
        if self.s.get("translation_locked"):
            return {"moved": False, "why": f"translations locked: {self.s['translation_locked']}"}
        here = self.to_origin(self.pose_now())
        trav = self.compute(lambda: self.trav_from(here))
        areas = self.s.setdefault("areas", [list(self.s["origin"])])
        first = areas[0]
        avoid = [self.to_origin(a)[:2] for a in areas]
        cands = P.relocation_target(trav, avoid, max_m=RELOCATE_MAX_M)
        if cands is not None:
            o = self.s["origin"]
            c, s_ = math.cos(o[2]), math.sin(o[2])
            gx, gy = o[0] + c * cands["x"] - s_ * cands["y"], o[1] + s_ * cands["x"] + c * cands["y"]
            if math.hypot(gx - first[0], gy - first[1]) > SESSION_RADIUS_M:
                cands = None
        self.ledger.append("relocate_plan", area=k, start_clearance_m=round(trav.start_clr, 3),
                           reachable_cells=int(np.isfinite(trav.dist).sum()),
                           chosen=None if cands is None else {"x": round(cands["x"], 2), "y": round(cands["y"], 2),
                                                              "route": [[round(a, 2), round(b, 2)] for a, b in cands["route"]],
                                                              "score": cands["score"]})
        if cands is None:
            return {"moved": False, "why": "no reachable alternative observation area"}
        st = self.stage(n)
        st["motion_budget"] = min(MOTION_CEILING.get(n, 10 ** 6), self.motion_budget(n) + RELOCATION_MOTIONS)
        self.save()
        p0 = self.pose_now()
        goal = P.Viewpoint(id=f"A{k}", index=0, split="fit", round=0, x=cands["x"], y=cands["y"], yaw=0.0,
                           route=[list(p) for p in cands["route"]])
        try:
            for _ in range(3):
                pose = self.to_origin(self.pose_now())
                reqs = P.legs_along(pose, P.legs_route(self.trav_from(pose), goal), None)
                if not any(r["kind"] == "walk" for r in reqs):
                    break
                for r in reqs:
                    res = self.guarded_motion(n, f"A{k}_walk", r)
                    if r["kind"] == "walk" and float(res.get("walked_m") or 0.0) < 0.05:
                        raise ObstacleBlocked("relocation walk did not move")
        except (ObstacleBlocked, SweptBlocked) as e:
            if isinstance(e, ObstacleBlocked):
                self.map_add_refusal(str(e))
            self.ledger.append("relocate_stopped", area=k, reason=str(e))
        p1 = self.pose_now()
        walked = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        if walked < 0.3:
            return {"moved": False, "why": f"relocation walk got only {walked:.2f} m"}
        old = self.s["origin"]
        self.s["origin"] = list(p1)
        self.s["last_pose_odom"] = list(p1)
        self.s["area"] = k
        areas.append(list(p1))
        self.save()
        self.ledger.append("origin_relocated", area=k, old_origin=old, new_origin=list(p1), walked_m=round(walked, 3),
                           why="no usable viewpoints in the previous area: alternative observation area")
        self.publish_origin()
        return {"moved": True, "walked_m": walked, "new_origin": list(p1)}

    def survey_pass(self, n: int, pre: str) -> dict:
        heads = P.survey_headings()
        feats = []
        self._escapes = 0
        for k, h in enumerate(heads):
            def do(k=k, h=h):
                try:
                    self.turn_to(n, f"{pre}H{k}", h)
                except ObstacleBlocked as e:
                    moved = self._escapes < SURVEY_ESCAPES and self.escape_blocked_turn(n, f"{pre}H{k}", str(e))
                    self._escapes += 1 if moved else 0
                    try:
                        if not moved:
                            raise
                        self.turn_to(n, f"{pre}H{k}", h)
                    except ObstacleBlocked as e2:
                        self.ledger.append("survey_heading_blocked", step=f"{pre}H{k}", reason=str(e2))
                        return {"heading": h, "valid": False, "blocked": str(e2), "pose_odom": list(self.pose_now()),
                                "segment": None}
                pose = self.pose_now()
                v = self.capture_static(n, f"{pre}survey_H{k}")
                out = {"heading": h, "valid": v["ok"], "pose_odom": list(pose), "segment": v["segment"]}
                if v["ok"]:
                    seg = os.path.join(self.sdir, "capture", v["segment"])
                    gray, _ = self.compute(lambda: S.load_static(seg))
                    xy = self.compute(lambda: self.cloud_xy_origin(seg, pose))
                    np.save(os.path.join(seg, "obstacles_xy_origin.npy"), xy.astype(np.float32))
                    out["image"] = P.image_features(gray) if gray is not None else {}
                return out
            feats.append(self.step(n, f"{pre}H{k}", do))
        def ret():
            try:
                self.turn_to(n, f"{pre}return", 0.0)
            except ObstacleBlocked as e:
                self.ledger.append("survey_return_blocked", reason=str(e))
            return {"ok": True}
        self.step(n, f"{pre}return", ret)
        def score():
            xy = [np.load(os.path.join(self.sdir, "capture", f["segment"], "obstacles_xy_origin.npy"))
                  for f in feats if f["valid"]]
            obst = P.obstacle_set(np.concatenate(xy)) if xy else np.zeros((0, 2))   # every occupied voxel
            ranges = P.scan_from_cloud(obst)
            hf = []
            for f in feats:
                d = dict(f.get("image", {}))
                d.update(P.lidar_features(ranges, f["heading"]))
                d["free_ahead_m"] = P.range_at(ranges, f["heading"])
                d["valid"] = f["valid"]
                hf.append(d)
            sc = P.score_headings(hf)
            sc = [s if f["valid"] else 0.0 for s, f in zip(sc, feats)]
            out = {"headings": heads, "features": hf, "scores": sc, "ranges": ranges.tolist()}
            os.makedirs(os.path.join(self.sdir, "results", "survey"), exist_ok=True)
            np.save(os.path.join(self.sdir, "results", "survey", "obstacles_xy.npy"), obst.astype(np.float32))
            write_json_atomic(os.path.join(self.sdir, "results", "survey", "survey.json"), out)
            write_json_atomic(os.path.join(self.sdir, "results", "survey", f"survey_{pre or 'start'}.json"), out)
            np.save(os.path.join(self.sdir, "results", "survey", f"obstacles_xy_{pre or 'start'}.npy"), obst.astype(np.float32))
            self.ledger.append("survey_scores", scores=sc, free_ahead=[h["free_ahead_m"] for h in hf])
            return {"valid_headings": sum(f["valid"] for f in feats), "blocked": sum(bool(f.get("blocked")) for f in feats)}
        r = self.step(n, f"{pre}score", lambda: self.compute(score))
        return r


    def st3_latency(self, n: int) -> str:
        for seq in range(1 + P.LATENCY_EXTRA_SEQUENCES):
            turns = P.latency_turn_sequence(seq)

            def plan(seq=seq, turns=turns):
                yaw0 = self.to_origin(self.pose_now())[2]
                sp = self.split()
                sp["latency"]["sequences"].append({"seq": seq, "yaw0_origin": yaw0, "turns": turns,
                                                   "planned_utc": utc()})
                sp["latency"]["active_sequence"] = seq
                self.write_split(sp)
                self.ledger.append("latency_split", seq=seq, turns=[(t["id"], t["split"]) for t in turns])
                return {"yaw0": yaw0}
            yaw0 = self.step(n, f"seq{seq}_split", plan)["yaw0"]
            for t in turns:
                def do(t=t):
                    v = None
                    for attempt in range(self.cfg.capture_retries + 1):
                        self.turn_to(n, t["id"], yaw0 + t["start_rel_yaw"])   # repeatable pre-pose, not recorded
                        v = self.capture_moving(n, "yaw", t["id"], lambda: self.motion(n, t["id"], "turn", {"rad": t["rad"]}),
                                                kind="yaw")
                        if v["ok"]:
                            break
                    return {"segment": v["segment"], "valid": v["ok"], "split": t["split"]}
                self.step(n, t["id"], do)
            out = self.step(n, f"seq{seq}_tool", lambda seq=seq: self.tool_with_report(
                n, f"latency_seq{seq}", self.cfg.latency_cmd + ["--session", self.sdir, "--intrinsics", self.run_file("intrinsics"),
                                  "--segments"] + [t["segment"] for t in turns], "latency", f"seq{seq}"))
            rc, rep = out["rc"], out["report"]
            if rc == 0:
                return f"PASS (sequence {seq})"
            if rc != 2:
                raise StageFailed(f"latency tool error rc={rc}")
            l1 = gate(rep, "L1")
            if l1 is False and seq < P.LATENCY_EXTRA_SEQUENCES:
                self.ledger.append("decision", stage=n, what="L1 failed: another turn sequence", seq=seq + 1)
                continue
            raise StageFailed(f"latency FAIL (L1={l1}, L2={gate(rep, 'L2')}, fit_lag={rep.get('fit_lag_ms')}, "
                              f"heldout_lag={rep.get('heldout_lag_ms')})")
        raise StageFailed("latency: no sequence passed")

    def tool_with_report(self, n: int, name: str, cmd: list, report: str, tag: str) -> dict:
        """Run a tool, then keep a per-round copy of its report (the tool rewrites report.json each run)."""
        rc = self.run_tool(n, name, cmd)
        rep = self._report(report)
        if rep:
            write_json_atomic(os.path.join(self.sdir, "results", report, f"report_{tag}.json"), rep)
        self.ledger.append("tool_report", stage=n, tool=name, rc=rc, report=rep)
        return {"rc": rc, "report": rep}

    def _report(self, name: str) -> dict:
        p = os.path.join(self.sdir, "results", name, "report.json")
        try:
            with open(p) as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def plan_round(self, n: int, sid: str, count: int, round_no: int, weak_axes=None) -> list[dict]:
        def plan():
            sv = self.survey()
            allv, obst = self.viewpoints(), self.obstacles()
            area = self.s.get("area", 0)
            existing = [v for v in allv if v.area == area]
            first = max([v.index for v in allv], default=0) + 1
            vps = self.compute(lambda: P.plan_viewpoints(
                sv["scores"], sv["features"], np.array(sv["ranges"]), count, existing, round_no=round_no,
                weak_axes=weak_axes, geofence_m=self.cfg.geofence_m, obstacles=obst, first_index=first, area=area))
            self.add_viewpoints(vps)     # split.json first, then any capture
            self.add_motion_budget(n, [v.to_dict() for v in vps])
            self.ledger.append("plan", stage=n, round=round_no, weak_axes=weak_axes,
                               viewpoints=[v.to_dict() for v in vps])
            return [v.to_dict() for v in vps]
        return self.step(n, sid, plan)

    def visit(self, n: int, sid: str, vpd: dict) -> dict:
        vp = vp_from_dict(vpd)

        def do():
            try:
                mv = self.capture_moving(n, "scene", f"move_{vp.id}", lambda: (self.go_to(n, vp.id, vp), "ok")[1])
            except MotionRefused as e:
                self.mark_viewpoint(vp.id, False)
                self.ledger.append("viewpoint_unreachable", viewpoint=vp.id, reason=str(e))
                return {"id": vp.id, "split": vp.split, "valid": False, "reason": f"unreachable: {e}"}
            pose_odom = self.pose_now()
            pose = self.to_origin(pose_odom)
            st = self.capture_static(n, vp.id)
            if st["ok"]:
                self.map_add_segment(st["segment"], pose_odom, f"static view {vp.id}")
            self.mark_viewpoint(vp.id, st["ok"], pose)
            return {"id": vp.id, "split": vp.split, "valid": st["ok"], "moving_valid": mv["ok"],
                    "pose_origin": list(pose), "reasons": st["reasons"]}
        return self.step(n, sid, do)

    def ordered(self, vps: list) -> list:
        """Visit order for a planned round (deterministic from the plan and the map; split labels unchanged)."""
        if not vps:
            return vps
        here = self.to_origin(self.pose_now())
        trav = self.compute(lambda: self.trav_from(here))
        by_id = {v["id"]: v for v in vps}
        return [by_id[v.id] for v in P.visit_order([vp_from_dict(v) for v in vps], trav)]

    def st4_viewpoints(self, n: int) -> str:
        """Plan and visit viewpoints in the current area; if the area yields too few (fewer than MIN_PLANNED
        planned, or too few valid after one top-up), recover: relocate to an alternative observation area,
        resurvey, replan. At most MAX_RELOCATIONS areas after the start, all through the qualified primitives."""
        res: list = []

        def counts(rs):
            return (sum(r["valid"] for r in rs if r["split"] == "fit"),
                    sum(r["valid"] for r in rs if r["split"] == "heldout"))
        why = ""
        for k in range(MAX_RELOCATIONS + 1):
            pre = "" if k == 0 else f"A{k}_"
            if k > 0:
                mv = self.step(n, f"{pre}relocate", lambda k=k: self.relocate(n, k))
                if not mv.get("moved"):
                    why += f"; area {k}: {mv.get('why')}"
                    break
                sv = self.survey_pass(n, pre)
                if sv["valid_headings"] < P.N_HEADINGS - 2:
                    why += f"; area {k}: only {sv['valid_headings']} survey headings valid"
                    continue
            vps = self.plan_round(n, f"{pre}plan0", P.INITIAL_VIEWPOINTS, 0)
            if len(vps) < P.MIN_PLANNED:
                why += f"; area {k}: {len(vps)} viewpoints planned (< {P.MIN_PLANNED})"
                self.ledger.append("recovery", stage=n, area=k, why=f"{len(vps)} viewpoints planned")
                continue
            res += [self.visit(n, v["id"], v) for v in self.ordered(vps)]
            fit, held = counts(res)
            if held < P.MIN_HELDOUT or fit < P.MIN_HELDOUT:
                extra = self.plan_round(n, f"{pre}plan0b", 3 * max(1, P.MIN_HELDOUT - held), 0)
                res += [self.visit(n, v["id"], v) for v in self.ordered(extra)]
                fit, held = counts(res)
            if held >= P.MIN_HELDOUT and fit >= P.MIN_HELDOUT:
                return f"fit={fit} heldout={held}" + (f" (area {k} after {k} relocations)" if k else "")
            why += f"; area {k}: valid fit={fit} heldout={held}"
            self.ledger.append("recovery", stage=n, area=k, why=f"valid fit={fit} heldout={held}")
        fit, held = counts(res)
        raise StageFailed(f"valid viewpoints fit={fit} heldout={held} (need {P.MIN_HELDOUT} each){why}")

    def st5_calibrate(self, n: int) -> str:
        for r in range(P.MAX_REPLAN_ROUNDS + 1):
            out = self.step(n, f"cal{r}", lambda r=r: self.tool_with_report(
                n, f"calibrate_r{r}", self.cfg.calibrate_cmd + ["--session", self.sdir, "--intrinsics", self.run_file("intrinsics")]
                + (["--final"] if r == P.MAX_REPLAN_ROUNDS else []),
                "calibrate", f"r{r}"))
            rc, rep = out["rc"], out["report"]
            if rc == 0:
                return "PASS"
            if rc == 2:
                raise StageFailed(f"calibration FAIL (bars not met; no tuning retry): {summary(rep)}")
            if rc != 4:
                raise StageFailed(f"calibrate tool error rc={rc}")
            weak = rep.get("weak_axes") or []
            if r == P.MAX_REPLAN_ROUNDS:
                raise StageFailed(f"FAIL: insufficient data after {P.MAX_REPLAN_ROUNDS} re-plan rounds (weak axes {weak})")
            self.ledger.append("decision", stage=n, what="INSUFFICIENT: re-plan toward weak axes", round=r + 1,
                               weak_axes=weak)
            vps = self.plan_round(n, f"plan_r{r + 1}", P.MAX_VIEWS_PER_ROUND, r + 1, weak)
            for v in vps:
                self.visit(n, f"r{r + 1}_{v['id']}", v)
        raise StageFailed("unreachable")

    def st6_evaluate(self, n: int) -> str:
        def ev():
            if self.cfg.evaluate_cmd:
                rc = self.run_tool(n, "evaluate", self.cfg.evaluate_cmd + ["--session", self.sdir])
                rep = self._report("evaluate")
                return {"rc": rc, "verdict": rep.get("verdict")}
            cal = self._report("calibrate")
            out = {"claim": "geometric consistency (held-out viewpoints of this session)",
                   "absolute_accuracy": "not measurable without external ground truth",
                   "calibrate_verdict": cal.get("verdict"),
                   "heldout": {k: cal.get(k) for k in ("H1", "H2", "H3") if k in cal},
                   "r1_e1_rotation_diff_deg": cal.get("r1_e1_rotation_diff_deg"),
                   "pole_candidate_diff": cal.get("pole_candidate_diff"),
                   "latency": self._report("latency") or None}
            out["verdict"] = "PASS" if str(cal.get("verdict", "")).upper() == "PASS" else "FAIL"
            os.makedirs(os.path.join(self.sdir, "results", "evaluate"), exist_ok=True)
            write_json_atomic(os.path.join(self.sdir, "results", "evaluate", "report.json"), out)
            return {"rc": 0 if out["verdict"] == "PASS" else 2, "verdict": out["verdict"]}
        r = self.step(n, "evaluate", ev)
        if r["rc"] != 0:
            raise StageFailed(f"evaluation {r.get('verdict')} (rc {r['rc']})")
        return "PASS"

    def st7_clockab(self, n: int) -> str:
        """Registered NVDEC/VIC A/B, procedure unchanged: relay + camera + depth only, robot still.

        The primitive_server/safety layer is stopped first (robot keeps its posture, nothing can move it),
        and the MOSAIC relay runs standalone: exactly one relay, no go2_localization.
        """
        # Sit first: once the safety layer stops, nothing supervises the posture, so the robot spends the
        # ~10 min A/B lying down (still a static view; the registration asks for robot still).
        sat = self.step(n, "sit", lambda: self.motion(n, "clockab_sit", "sit"))
        if not sat.get("ok"):
            raise StageFailed(f"could not sit before clockab: {sat.get('reason')}")
        cfg = self.step(n, "config", lambda: {"rc": self.run_tool(n, "clockab_config", self.cfg.clockab_config_cmd)})
        if cfg["rc"] != 0:
            raise StageFailed(f"could not switch to the registered clockab configuration (rc {cfg['rc']})")

        def check():
            pubs = self.tx.publisher_count(self.cfg.odom_topic)
            tf = self.tx.tf_ok("odom", "base_link")
            return {"odom_publishers": pubs, "tf_odom_base_link": tf}
        c = self.step(n, "config_check", check)
        if c["odom_publishers"] != 1:
            raise StageFailed(f"{c['odom_publishers']} /odom publishers (exactly one relay required)")
        def run_ab():
            while self.probe.pids_matching("clockab_run"):   # a clockab left by a killed runner: let it end
                self.ledger.append("clockab_wait", why="an earlier clockab_run is still running; never two at once")
                self.tick(5.0)
            return {"rc": self.run_tool(n, "clockab", self.cfg.clockab_cmd + [self.cfg.commit])}
        rc = self.step(n, "run", run_ab)["rc"]
        log = os.path.join(self.sdir, "logs", "clockab.log")
        m = None
        if os.path.exists(log):
            with open(log) as f:
                m = re.findall(r"clockab: done \(analysis exit (\d+)", f.read())
        if rc != 0 or not m:
            raise StageFailed(f"clockab did not finish (rc {rc})")
        if int(m[-1]) != 0:
            raise StageFailed(f"clockab analysis exit {m[-1]} (INVALID run)")
        return "done (analysis exit 0)"

    def st_late(self, n: int) -> str:
        raise StageFailed("not implemented")   # stub: never reached unless enabled and stage 6 passed

    # ================================================================ main loop
    def needs_met(self, n: int) -> tuple[bool, str]:
        unmet = [d for d in STAGES[n][1] if self.stage(d)["status"] != "passed"]
        return (not unmet, ", ".join(f"{d} ({STAGES[d][0]}: {self.stage(d)['status']})" for d in unmet))

    def run(self, resume: bool = False) -> int:
        fn = {0: self.st0_preflight, 1: self.st1_bringup, 2: self.st2_survey, 3: self.st3_latency,
              4: self.st4_viewpoints, 5: self.st5_calibrate, 6: self.st6_evaluate, 7: self.st7_clockab}
        dry = self.s.get("dry_run", False)
        if resume:
            self.reap_orphans()
            checks = self.preflight_checks()
            fails = [c for c in checks if c["result"] == "FAIL"]
            if fails:
                self.ledger.append("resume_refused", fails=fails)
                return 3
        ensured = False
        if not dry:
            self.tx.start_heartbeat(lambda: self.last_tick, self.s["session"])
        try:
            for n in self.s["stages_selected"]:
                st = self.stage(n)
                if st["status"] in DONE:
                    continue
                name = STAGES[n][0]
                if n in LATE_STAGES:
                    ok, why = self.needs_met(n)
                    reason = ("prerequisite not met: stages 8-10 are disabled until stage 6 has passed on the real "
                              "robot and --enable-late-stages is given" if not self.cfg.enable_late_stages
                              else f"prerequisite not met: {why}")
                    if not (self.cfg.enable_late_stages and ok):
                        self.finish(n, "skipped", reason)
                        continue
                if dry and n != 0:
                    self.finish(n, "skipped", f"dry-run: would run {name} with budget {STAGES[n][3]}")
                    continue
                ok, why = self.needs_met(n)
                if not ok:
                    self.finish(n, "skipped", f"prerequisite not met: {why}")
                    continue
                if n in TRANSLATION_STAGES and self.s.get("translation_locked"):
                    self.finish(n, "failed", f"translation refused: {self.s['translation_locked']}")
                    continue
                if resume and not ensured and n not in (0, 1, 7) and 1 in self._deps(n):
                    ensured = True
                    self.ensure_bringup()
                self.run_stage(n, fn.get(n, self.st_late))
        finally:
            self.tx.stop_heartbeat()
        self.s["state"] = "DONE"
        self.save()
        summ = {k: {"name": v["name"], "status": v["status"], "reason": v["reason"]} for k, v in self.s["stages"].items()}
        write_json_atomic(os.path.join(self.sdir, "results", "summary.json"), summ)
        self.ledger.append("session_end", stages=summ)
        return 0

    def reap_orphans(self) -> None:
        """Recorders of this session left running by a killed runner: end them cleanly (SIGINT)."""
        import signal as sg
        for pid in self.probe.pids_matching(os.path.join(self.sdir, "capture")):
            try:
                os.kill(pid, sg.SIGINT)
                self.ledger.append("orphan_recorder_stopped", pid=pid)
            except OSError:
                pass
        self.tick(1.0 if self.probe.pids_matching(os.path.join(self.sdir, "capture")) else 0.0)

    def _deps(self, n: int) -> set:
        out, todo = set(), list(STAGES[n][1])
        while todo:
            d = todo.pop()
            if d not in out:
                out.add(d)
                todo += STAGES[d][1]
        return out

    def ensure_bringup(self) -> None:
        """After a resume our processes may be gone (Orin reboot): check, restart once, re-establish origin."""
        h = self.bringup.health()
        if not h["ok"]:
            self.ledger.append("bringup_restart", reasons=h["reasons"])
            self.bringup.start()
            h = self.bringup.health()
            if not h["ok"]:
                raise StageFailed("bringup unhealthy on resume: " + "; ".join(h["reasons"]))
        self.establish_origin()

    def run_stage(self, n: int, fn) -> None:
        st = self.stage(n)
        b = STAGES[n][3]
        while True:
            st["status"] = "running"
            st["attempts"] += 1
            self._stage_t0 = time.monotonic()
            self.save()
            self.ledger.append("stage_start", stage=n, name=STAGES[n][0], attempt=st["attempts"], budget=b)
            try:
                msg = fn(n)
                self._acc(st)
                self.finish(n, "passed", msg)
                return
            except (StageFailed, MotionRefused) as e:
                self._acc(st)
                st["running_step"] = None
                if isinstance(e, MotionRefused) or st["attempts"] >= b["attempts"] or "budget" in str(e) \
                        or "FAIL" in str(e) or "safety" in str(e) or "locked" in str(e):
                    self.finish(n, "failed", str(e))
                    return
                self.ledger.append("stage_retry", stage=n, reason=str(e))
            except Exception as e:  # noqa: BLE001 - a crash in one stage must not end the session
                self._acc(st)
                st["running_step"] = None
                import traceback
                self.ledger.append("stage_error", stage=n, traceback=traceback.format_exc()[-3000:])
                self.finish(n, "failed", f"error: {type(e).__name__}: {e}")
                return

    def _acc(self, st: dict) -> None:
        st["wall_s"] = round(st["wall_s"] + time.monotonic() - self._stage_t0, 2)

    def finish(self, n: int, status: str, reason: str) -> None:
        st = self.stage(n)
        st["status"], st["reason"] = status, reason
        self.save()
        self.ledger.append("stage_end", stage=n, name=STAGES[n][0], status=status, reason=reason,
                           attempts=st["attempts"], motions=st["motions"], wall_s=st["wall_s"])


def gate(rep: dict, key: str):
    """Assumed latency report shape: {"gates": {"L1": {"pass": bool}, ...}} or {"L1": bool|{"pass": bool}}."""
    for src in (rep.get("gates", {}), rep):
        v = src.get(key) if isinstance(src, dict) else None
        if isinstance(v, bool):
            return v
        if isinstance(v, dict) and isinstance(v.get("pass"), bool):
            return v["pass"]
    return None


def summary(rep: dict) -> str:
    return json.dumps({k: rep.get(k) for k in ("verdict", "H1", "H2", "H3", "weak_axes") if k in rep})[:400]


class ProcBringup:
    """Real bringup through jetson_lab.sh (GSN_RUN = session folder, so logs/pids live there)."""

    def __init__(self, runner: Runner):
        self.r = runner

    def start(self) -> dict:
        mode = self.r.s.get("motion", self.r.cfg.motion)
        rc = self.r.run_tool(1, "bringup", self.r.cfg.bringup_cmd + [mode])
        if rc != 0:
            raise StageFailed(f"bringup command rc={rc} (logs/bringup.log)")
        return {"rc": rc, "intrinsics": self.r.run_file("intrinsics"), "extrinsics": self.r.run_file("extrinsics")}

    def ours_alive(self) -> bool:
        p = os.path.join(self.r.sdir, "pids", "safety")
        try:
            return self.r.probe.pid_alive(int(open(p).read().strip()))
        except (OSError, ValueError):
            return False

    def health(self) -> dict:
        c = self.r.cfg
        rates = self.r.tx.topic_rates([c.camera_topic, c.cloud_topic, c.odom_topic, c.depth_topic], c.rate_window_s)
        reasons = [f"{t} {r:.1f} Hz" for t, r in rates.items() if r < 1.0]
        pubs = self.r.tx.publisher_count(c.odom_topic)
        if pubs != 1:
            reasons.append(f"{pubs} /odom publishers (exactly one relay)")
        tf = self.r.tx.tf_ok("odom", "base_link")
        if tf is False:
            reasons.append("no TF odom->base_link (lidar_depth_node needs it)")
        out = {"ok": not reasons, "reasons": reasons, "rates": rates, "odom_publishers": pubs, "tf_odom_base_link": tf}
        self.r.ledger.append("bringup_health", **out)
        return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.path.expanduser("~/gsn_lab/sessions"))
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--session", help="new session id (default: UTC now)")
    g.add_argument("--resume", help="resume this session id")
    ap.add_argument("--stages", help="e.g. 0-7 or 0,1,3 (new sessions only)")
    ap.add_argument("--dry-run", action="store_true", help="preflight only (read-only); later stages listed, not run")
    ap.add_argument("--config", help="JSON overrides for Config")
    ap.add_argument("--enable-late-stages", action="store_true", help="stages 8-10 (also need stage 6 passed)")
    ap.add_argument("--motion", choices=["live", "dry"], default=None,
                    help="bridge dry_run:=false (live) or true (dry); new sessions only, default dry. "
                         "Independent of --dry-run, which stops after preflight")
    ap.add_argument("--commit", default=None)
    ap.add_argument("--transport", choices=["ros", "fake"], default="ros")
    ap.add_argument("--fake-world", help="fake transport world file (tests / desk rehearsal)")
    a = ap.parse_args(argv)
    cfg = Config.load(a.config, commit=a.commit, enable_late_stages=a.enable_late_stages or None, motion=a.motion)
    sid = a.resume or a.session or datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    sdir = os.path.join(os.path.expanduser(a.root), sid)
    if a.resume and not os.path.exists(os.path.join(sdir, "session.json")):
        print(f"no session {sdir}", file=sys.stderr)
        return 2
    if not a.resume and os.path.exists(os.path.join(sdir, "session.json")):
        print(f"session {sid} exists: use --resume", file=sys.stderr)
        return 2
    os.makedirs(sdir, exist_ok=True)
    pidf = os.path.join(sdir, "runner.pid")
    probe = SystemProbe()
    if os.path.exists(pidf):
        try:
            old = int(open(pidf).read().strip())
            if old != os.getpid() and probe.pid_alive(old):
                print(f"runner already running for {sid} (pid {old})", file=sys.stderr)
                return 4
        except ValueError:
            pass
    with open(pidf, "w") as f:
        f.write(str(os.getpid()))
    active = os.path.join(os.path.expanduser(a.root), "active")   # jetson_lab.sh down finds our pidfiles here
    tmp_link = f"{active}.tmp{os.getpid()}"
    os.symlink(sdir, tmp_link)
    os.replace(tmp_link, active)
    if a.transport == "fake":
        from fakes import FakeTransport, FakeProbe, FakeBringup
        tx = FakeTransport(a.fake_world)
        probe = FakeProbe(a.fake_world)
        runner = Runner(sdir, cfg, tx, probe)
        runner.bringup = FakeBringup(runner, a.fake_world)
    else:
        from transport import RosTransport
        tx = RosTransport(odom_topic=cfg.odom_topic)
        runner = Runner(sdir, cfg, tx, probe)
    print(f"autolab session {sid} in {sdir}", flush=True)
    try:
        if a.resume:
            runner.load_session()
            if a.motion and a.motion != runner.s.get("motion"):
                runner.ledger.append("motion_arg_ignored", asked=a.motion, session=runner.s.get("motion"),
                                     why="the motion mode is fixed when the session starts")
            if a.enable_late_stages:
                runner.cfg.enable_late_stages = True
        else:
            runner.new_session(sid, parse_stages(a.stages), a.dry_run)
        rc = runner.run(resume=bool(a.resume))
    finally:
        tx.close()
    print(f"autolab session {sid}: {'done' if rc == 0 else f'stopped rc={rc}'}", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
