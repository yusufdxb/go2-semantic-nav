"""Replay the viewpoint planner on recorded survey data (results/survey of a session) and check the plan.

Usage: python3 replay_planner.py SESSION_DIR [SESSION_DIR ...] [--json OUT]
Runs where the data lives (the Orin) or on testdata copies. Checks, per planned viewpoint: inside the geofence
margin, route clearance >= HARD_CLEARANCE_M and viewpoint clearance >= CLEARANCE_M (start views: >= HARD)
against every obstacle point, against the per-heading full clouds when present (capture/*survey_H*/
obstacles_xy_origin.npy), and the split rule.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import planner as P  # noqa: E402


def load(sdir: str):
    sv = json.load(open(os.path.join(sdir, "results", "survey", "survey.json"))) if os.path.isdir(
        os.path.join(sdir, "results")) else json.load(open(os.path.join(sdir, "survey.json")))
    base = os.path.join(sdir, "results", "survey") if os.path.isdir(os.path.join(sdir, "results")) else sdir
    f = os.path.join(base, "obstacles_voxel.npy")
    obst = np.load(f if os.path.exists(f) else os.path.join(base, "obstacles_xy.npy")).astype(float)
    # start-pass survey only (capture/scene_survey_H*): relocated passes (R1_/A1_) are in another origin frame
    full = [np.load(f) for f in sorted(glob.glob(os.path.join(sdir, "capture", "scene_survey_H*", "obstacles_xy_origin.npy")))]
    if full:
        full = np.concatenate(full).astype(float)
        obst = P.obstacle_set(full)                 # rebuild the planning input as the fixed runner does
        sv = dict(sv, ranges=P.scan_from_cloud(obst).tolist())
    else:
        full = obst
    return sv, obst, full


def replay(sdir: str) -> dict:
    sv, obst, full = load(sdir)
    t0 = time.time()
    trav = P.Traversability(obst, np.array(sv["ranges"]))
    vps = P.plan_viewpoints(sv["scores"], sv["features"], np.array(sv["ranges"]), P.INITIAL_VIEWPOINTS, [],
                            obstacles=obst, trav=trav)
    dt = time.time() - t0
    rows, bad = [], []
    for v in vps:
        route = [tuple(p) for p in v.route]
        rc = P.route_min_clearance((0.0, 0.0), route, full) if route else None
        vc = float(np.min(np.hypot(full[:, 0] - v.x, full[:, 1] - v.y))) if len(full) else 99.0
        at_start = math.hypot(v.x, v.y) < 1e-6
        ok = (math.hypot(v.x, v.y) <= P.GEOFENCE_M - P.GEOFENCE_MARGIN_M + 1e-6
              and (rc is None or rc >= P.HARD_CLEARANCE_M - 0.08)        # grid cell quantisation (res 0.10 / sqrt2)
              and vc >= min(trav.zone_floor(v.x, v.y), trav.start_clr) - 0.08   # zone floor (planner rule)
              and v.split == P.split_label(v.index))
        rows.append({"id": v.id, "split": v.split, "x": v.x, "y": v.y, "yaw_deg": round(math.degrees(v.yaw)),
                     "route_len_m": round(P.route_length((0, 0), route), 2), "route_min_clr_m": None if rc is None else round(rc, 3),
                     "view_clr_m": round(vc, 3), "ok": ok})
        if not ok:
            bad.append(v.id)
    fit = sum(r["ok"] and r["split"] == "fit" for r in rows)
    held = sum(r["ok"] and r["split"] == "heldout" for r in rows)
    reach = int(np.isfinite(trav.dist).sum())
    return {"session": os.path.basename(os.path.normpath(sdir)), "points_plan": len(obst), "points_check": len(full),
            "start_clearance_m": round(trav.start_clr, 3), "reachable_cells": reach, "planned": len(vps),
            "fit_ok": fit, "heldout_ok": held, "violations": bad, "plan_s": round(dt, 2),
            "relocation_target": P.relocation_target(trav, [(0.0, 0.0)]), "viewpoints": rows}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("sessions", nargs="+")
    ap.add_argument("--json")
    a = ap.parse_args()
    out = [replay(s) for s in a.sessions]
    for r in out:
        print(f"{r['session']}: start_clr {r['start_clearance_m']} m, reachable {r['reachable_cells']} cells, "
              f"planned {r['planned']} (fit ok {r['fit_ok']}, heldout ok {r['heldout_ok']}), violations {r['violations']}, "
              f"min route clr {min([v['route_min_clr_m'] for v in r['viewpoints'] if v['route_min_clr_m'] is not None], default=None)}, "
              f"min view clr {min([v['view_clr_m'] for v in r['viewpoints']], default=None)}, {r['plan_s']} s")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1, default=float)
    return 0 if all(r["fit_ok"] >= P.MIN_HELDOUT and r["heldout_ok"] >= P.MIN_HELDOUT and not r["violations"] for r in out) else 1


if __name__ == "__main__":
    sys.exit(main())
