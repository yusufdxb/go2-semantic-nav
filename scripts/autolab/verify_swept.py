"""Independent swept-footprint verification of the executed motion sequence (own geometry, not the planner's
clearance grid).

For a recorded session: plan the viewpoints as the runner does, then simulate execution in planned order from the
start pose: for each viewpoint the route is searched from the pose the robot would actually be at, turned into
primitive requests (planner.legs_to), and every request is swept with the GO2 body:
  walk  : the body rectangle (BODY_L x BODY_W, centred on the base) swept along the segment = a rectangle of
          length L + BODY_L, width BODY_W, oriented along the segment
  turn  : the disc swept by the rotating body (radius = half-diagonal)
A return inside the swept area inflated by MARGIN_M is a collision. Checked against every raw return of the
start-pass survey clouds (capture/scene_survey_H*/obstacles_xy_origin.npy), not the planning voxels.

Usage: python3 verify_swept.py SESSION_DIR [...] [--json OUT]   (exit 0 = no collision anywhere)
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import planner as P  # noqa: E402

BODY_L, BODY_W = 0.70, 0.31        # GO2 body footprint (m)
MARGIN_M = 0.05
HALF_DIAG = math.hypot(BODY_L / 2, BODY_W / 2)


def walk_hits(raw, x0, y0, yaw, m):
    c, s = math.cos(yaw), math.sin(yaw)
    d = raw - np.array([x0, y0])
    along = c * d[:, 0] + s * d[:, 1]
    across = -s * d[:, 0] + c * d[:, 1]
    inside = ((along >= -BODY_L / 2 - MARGIN_M) & (along <= m + BODY_L / 2 + MARGIN_M)
              & (np.abs(across) <= BODY_W / 2 + MARGIN_M))
    gap_along = np.maximum(0, np.maximum(-BODY_L / 2 - along, along - m - BODY_L / 2))
    gap = np.hypot(gap_along, np.maximum(0, np.abs(across) - BODY_W / 2))
    return int(inside.sum()), float(gap.min()) if len(gap) else 99.0


def turn_hits(raw, x, y):
    r = np.hypot(raw[:, 0] - x, raw[:, 1] - y)
    return int((r <= HALF_DIAG + MARGIN_M).sum()), float(r.min() - HALF_DIAG) if len(r) else 99.0


def verify(sdir: str) -> dict:
    base = os.path.join(sdir, "results", "survey")
    sv = json.load(open(os.path.join(base, "survey.json"))) if os.path.isdir(base) else json.load(open(os.path.join(sdir, "survey.json")))
    files = sorted(glob.glob(os.path.join(sdir, "capture", "scene_survey_H*", "obstacles_xy_origin.npy")))
    if files:
        raw = np.concatenate([np.load(f) for f in files]).astype(float)
        obst = P.obstacle_set(raw)
    else:   # testdata fixture: voxels are both input and check set
        obst = np.load(os.path.join(sdir, "obstacles_voxel.npy")).astype(float)
        raw = obst
    ranges = P.scan_from_cloud(obst)
    trav0 = P.Traversability(obst, ranges)
    vps = P.plan_viewpoints(sv["scores"], sv["features"], ranges, P.INITIAL_VIEWPOINTS, [], obstacles=obst, trav=trav0)
    vps = P.visit_order(vps, trav0)          # the order the runner visits them in
    pose = (0.0, 0.0, 0.0)
    walks = turns = 0
    hits, min_walk_gap, min_turn_gap, unreachable = [], 99.0, 99.0, []
    for v in vps:
        trav = P.Traversability(obst, ranges, start=pose[:2])
        if math.hypot(v.x - pose[0], v.y - pose[1]) >= P.ARRIVE_M and trav.route(v.x, v.y) is None:
            unreachable.append(v.id)
            continue
        for r in P.legs_to(pose, v, None, trav=trav):
            x, y, yaw = pose
            if r["kind"] == "turn":
                turns += 1
                n, g = turn_hits(raw, x, y)
                min_turn_gap = min(min_turn_gap, g)
            else:
                walks += 1
                n, g = walk_hits(raw, x, y, yaw, r["args"]["m"])
                min_walk_gap = min(min_walk_gap, g)
            if n:
                hits.append({"viewpoint": v.id, "req": r, "pose": [round(p, 3) for p in pose], "points": n})
            pose = P.predicted_end(pose, [r])
    return {"session": os.path.basename(os.path.normpath(sdir)), "raw_points": int(len(raw)), "viewpoints": len(vps),
            "unreachable": unreachable, "walks": walks, "turns": turns, "collisions": hits,
            "min_walk_gap_m": round(min_walk_gap, 3), "min_turn_gap_m": round(min_turn_gap, 3)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--json")
    a = ap.parse_args()
    out = [verify(s) for s in a.sessions]
    for r in out:
        print(f"{r['session']}: {r['viewpoints']} viewpoints, {r['walks']} walks, {r['turns']} turns over "
              f"{r['raw_points']} raw returns: collisions {len(r['collisions'])}, unreachable {r['unreachable']}, "
              f"min body gap walking {r['min_walk_gap_m']} m, turning {r['min_turn_gap_m']} m")
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
    return 0 if all(not r["collisions"] for r in out) else 1


if __name__ == "__main__":
    sys.exit(main())
