"""Desk-rehearsal and test fakes: a file-backed fake robot world, no ROS.

The world file (JSON, flock-guarded) is shared by the runner process, the fake recorder and the test,
so a test can kill -9 the runner, flip the e-stop, or add a GROOT process while a session runs.
The fake primitive server inside FakeTransport enforces the contract's limits (turn <= pi/2, walk
0.10-1.0 m, backup <= 0.3 m, geofence 2.5 m, one request at a time, heartbeat <= 1.5 s, e-stop).
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import math
import os
import time

from transport import Heartbeat, Transport

DEFAULT_WORLD = {
    "pose": [0.4, -0.2, 0.3],          # base pose in odom at session start (not the odom origin)
    "server_origin": None,
    "estop": False,
    "bridge_present": True,
    "guardian": {"state": "UNBOUND", "bound_token": None},
    "soc": 80.0, "motor_max_c": 41.0, "lowstate_available": True,
    "procs": [],
    "sport_on": True, "camera_ok": True, "odom_publishers": 1, "tf": True,
    "ours_alive": False,
    "exec_s": 0.01,
    "estop_on": [],                    # request-id substrings: that request ends ok:false "e-stop", e-stop stays on
    "rec_fail_once": [],               # segment folders recorded empty once
    "room": [-3.0, 3.6, -2.9, 3.1],    # walls (odom), xmin xmax ymin ymax
    "boxes": [[1.9, 0.8, 0.25]],       # obstacles x y half-size (odom)
    "requests": [],
    "bringup_started": 0,
    "hb_count": 0,
}


@contextlib.contextmanager
def world(path: str, write: bool = True):
    with open(path + ".lock", "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            with open(path) as f:
                w = json.load(f)
            yield w
            if write:
                tmp = path + ".tmp"
                with open(tmp, "w") as f:
                    json.dump(w, f)
                os.replace(tmp, path)
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def make_world(path: str, **over) -> str:
    w = json.loads(json.dumps(DEFAULT_WORLD))
    w.update(over)
    with open(path, "w") as f:
        json.dump(w, f)
    return path


def read(path: str) -> dict:
    with world(path, write=False) as w:
        return w


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class FakeTransport(Transport):
    def __init__(self, path: str):
        self.path = path
        self.pending: dict = {}
        self.hb_last = None
        self.hb = None
        self.busy_until = 0.0

    def pose(self):
        return tuple(read(self.path)["pose"])

    def topic_rates(self, topics, seconds):
        w = read(self.path)
        time.sleep(min(seconds, 0.01))
        out = {}
        for t in topics:
            if t.startswith("/utlidar"):
                out[t] = 150.0 if w["sport_on"] else 0.0
            else:
                out[t] = 15.0 if w["camera_ok"] else 0.0
        return out

    def publisher_count(self, topic):
        return read(self.path)["odom_publishers"]

    def tf_ok(self, parent, child):
        return read(self.path)["tf"]

    def guardian(self):
        return read(self.path)["guardian"]

    def bridge(self):
        w = read(self.path)
        return {"estopped": w["estop"], "inhibited": False} if w["bridge_present"] else None

    def lowstate(self):
        w = read(self.path)
        if not w["lowstate_available"]:
            return {"soc": None, "motor_max_c": None, "available": False}
        return {"soc": w["soc"], "motor_max_c": w["motor_max_c"], "available": True}

    # ---- fake primitive_server
    def send(self, req):
        now = time.monotonic()
        res = {"id": req["id"], "ok": True, "reason": "", "seconds": 0.0}
        with world(self.path) as w:
            if w["server_origin"] is None:
                w["server_origin"] = list(w["pose"])
            x, y, yaw = w["pose"]
            k, a = req["kind"], req.get("args", {})
            res["odom_start"] = [x, y, yaw]
            hb_age = None if self.hb_last is None else now - self.hb_last
            if hb_age is None or hb_age > 1.5:
                res.update(ok=False, reason=f"heartbeat stale ({hb_age}); lease released")
            elif now < self.busy_until:
                res.update(ok=False, reason="busy: one request at a time")
            elif w["estop"]:
                res.update(ok=False, reason="e-stop active")
            elif any(s in req["id"] for s in w["estop_on"]):
                w["estop_on"] = [s for s in w["estop_on"] if s not in req["id"]]
                w["estop"] = True
                res.update(ok=False, reason="e-stop pressed during primitive")
            elif k == "turn":
                if abs(a["rad"]) > math.pi / 2 + 1e-6:
                    res.update(ok=False, reason="limit: turn > pi/2")
                else:
                    yaw = wrap(yaw + a["rad"])
                    res["turned_rad"] = a["rad"]
            elif k == "walk":
                m = a["m"]
                ox, oy = w["server_origin"][:2]
                ex, ey = x + m * math.cos(yaw), y + m * math.sin(yaw)
                if not 0.10 - 1e-9 <= m <= 1.0 + 1e-9:
                    res.update(ok=False, reason="limit: walk outside 0.10-1.0 m")
                elif math.hypot(ex - ox, ey - oy) > 2.5:
                    res.update(ok=False, reason="geofence: end > 2.5 m from origin")
                else:
                    x, y = ex, ey
                    res["walked_m"] = m
            elif k == "backup":
                if a["m"] > 0.3:
                    res.update(ok=False, reason="limit: backup > 0.3 m")
            elif k in ("stand", "sit", "hold"):
                pass
            else:
                res.update(ok=False, reason=f"unknown kind {k}")
            w["pose"] = [x, y, yaw]
            res["odom_end"] = [x, y, yaw]
            w["requests"].append({"id": req["id"], "kind": k, "args": a, "ok": res["ok"], "reason": res["reason"]})
        self.busy_until = now + 0.0
        self.pending[req["id"]] = (now + read(self.path)["exec_s"], res)

    def result(self, req_id):
        v = self.pending.get(req_id)
        if v and time.monotonic() >= v[0]:
            del self.pending[req_id]
            return v[1]
        return None

    def start_heartbeat(self, alive, session):
        def pub(_s):
            self.hb_last = time.monotonic()
        self.hb = Heartbeat(pub, alive, session)

    def stop_heartbeat(self):
        if self.hb:
            self.hb.stop()
            self.hb = None


class FakeProbe:
    def __init__(self, path: str):
        self.path = path

    def cmdlines(self):
        return list(read(self.path)["procs"])

    def disk_free_gb(self, _p):
        return 100.0

    def pids_matching(self, needle):
        from transport import SystemProbe
        return SystemProbe().pids_matching(needle)

    def unix_time(self):
        return time.time()

    def pid_alive(self, pid):
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False


class FakeBringup:
    def __init__(self, runner, path: str):
        self.r, self.path = runner, path

    def start(self):
        with world(self.path) as w:
            w["bringup_started"] += 1
            w["ours_alive"] = True
        return {"rc": 0}

    def ours_alive(self):
        return read(self.path)["ours_alive"]

    def health(self):
        w = read(self.path)
        reasons = []
        if not w["camera_ok"]:
            reasons.append("/camera/front/image_raw 0.0 Hz")
        if w["odom_publishers"] != 1:
            reasons.append(f"{w['odom_publishers']} /odom publishers (exactly one relay)")
        if not w["tf"]:
            reasons.append("no TF odom->base_link")
        out = {"ok": not reasons, "reasons": reasons}
        self.r.ledger.append("bringup_health", **out)
        return out
