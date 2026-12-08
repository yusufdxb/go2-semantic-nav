"""Viewpoint planning across environments and on the recorded survey data of the four live sessions.

Each environment is a set of obstacle columns (origin frame). Every plan is checked against the raw points:
viewpoint and route clearance (footprint aware), geofence margin, split rule, determinism.
Recorded fixtures (testdata/sessions/<id>): survey.json from the session and obstacles_voxel.npy rebuilt on the
robot computer from the start-pass survey clouds (planner.obstacle_set of capture/scene_survey_H*).
"""
import glob
import json
import math
import os

import numpy as np
import pytest

import planner as P

HERE = os.path.dirname(os.path.abspath(__file__))
QUANT = 0.08   # grid cell quantisation (0.10 m cells, voxel 0.05 m) allowed on raw-point clearance checks


def wall(p0, p1, step=0.05):
    n = max(2, int(math.hypot(p1[0] - p0[0], p1[1] - p0[1]) / step))
    return np.linspace(p0, p1, n)


def box(cx, cy, h):
    return np.concatenate([wall((cx - h, cy - h), (cx + h, cy - h)), wall((cx + h, cy - h), (cx + h, cy + h)),
                           wall((cx + h, cy + h), (cx - h, cy + h)), wall((cx - h, cy + h), (cx - h, cy - h))])


def room(x0, x1, y0, y1):
    return np.concatenate([wall((x0, y0), (x1, y0)), wall((x1, y0), (x1, y1)), wall((x1, y1), (x0, y1)),
                           wall((x0, y1), (x0, y0))])


ENVS = {
    "open": room(-4, 4, -4, 4),
    "narrow": np.concatenate([wall((-4, -0.85), (4, -0.85)), wall((-4, 0.85), (4, 0.85)), wall((4, -0.85), (4, 0.85))]),
    "cluttered": np.concatenate([room(-3.5, 3.5, -3, 3)] + [box(x, y, 0.15) for x, y in
                                [(1.2, 0.9), (-1.1, 1.3), (0.2, -1.4), (-1.6, -0.9), (1.9, -0.7), (-0.4, 2.1), (2.2, 1.9)]]),
    "partially_obstructed": np.concatenate([room(-3, 4, -3, 3), wall((-0.6, 0.55), (1.4, 0.55)), box(-0.75, -0.2, 0.1)]),
}


def survey_like(obst):
    ranges = P.scan_from_cloud(obst)
    feats, scores = [], []
    for h in P.survey_headings():
        f = {"edge_density": 0.1, "texture": 0.5, "lateral_spread": 0.4}
        f.update(P.lidar_features(ranges, h))
        feats.append(f)
    return ranges, feats, P.score_headings(feats)


def check_plan(vps, trav, raw):
    assert len({v.id for v in vps}) == len(vps)
    for v in vps:
        assert v.split == P.split_label(v.index)
        assert math.hypot(v.x, v.y) <= P.GEOFENCE_M - P.GEOFENCE_MARGIN_M + 1e-6
        vc = float(np.min(np.hypot(raw[:, 0] - v.x, raw[:, 1] - v.y)))
        assert vc >= min(trav.zone_floor(v.x, v.y), trav.start_clr) - QUANT, (v.id, vc)
        assert vc >= P.FOOTPRINT_R_M                      # the body never overlaps a return
        if v.route:
            rc = P.route_min_clearance(trav.start, [tuple(p) for p in v.route], raw)
            assert rc >= min(trav.escape_floor(), trav.start_clr) - QUANT, (v.id, rc)
            assert rc >= P.FOOTPRINT_R_M


@pytest.mark.parametrize("name", list(ENVS))
def test_environments_plan_enough_safe_viewpoints(name):
    raw = ENVS[name]
    obst = P.obstacle_set(raw)
    ranges, feats, scores = survey_like(obst)
    trav = P.Traversability(obst, ranges)
    vps = P.plan_viewpoints(scores, feats, ranges, P.INITIAL_VIEWPOINTS, [], obstacles=obst, trav=trav)
    assert len(vps) >= P.MIN_PLANNED, name
    assert sum(v.split == "heldout" for v in vps) >= P.MIN_HELDOUT
    check_plan(vps, trav, raw)
    again = P.plan_viewpoints(scores, feats, ranges, P.INITIAL_VIEWPOINTS, [], obstacles=obst, trav=trav)
    assert [v.to_dict() for v in again] == [v.to_dict() for v in vps]


def test_tight_start_escapes_without_getting_closer():
    """Robot starts 0.55 m from a wall (below CLEARANCE_M): routes leave, never closer than it already is."""
    raw = np.concatenate([room(-3, 3, -3, 3), wall((-2, 0.55), (2, 0.55))])
    obst = P.obstacle_set(raw)
    ranges, feats, scores = survey_like(obst)
    trav = P.Traversability(obst, ranges)
    assert trav.start_clr < P.CLEARANCE_M
    vps = P.plan_viewpoints(scores, feats, ranges, P.INITIAL_VIEWPOINTS, [], obstacles=obst, trav=trav)
    assert len(vps) >= P.MIN_PLANNED
    check_plan(vps, trav, raw)
    assert any(math.hypot(v.x, v.y) > P.ESCAPE_M for v in vps)   # it does get out into working clearance


def test_boxed_in_start_has_no_route_and_no_relocation():
    raw = np.concatenate([room(-3, 3, -3, 3), box(0, 0, 0.45)])
    obst = P.obstacle_set(raw)
    ranges, feats, scores = survey_like(obst)
    trav = P.Traversability(obst, ranges)
    assert trav.start_clr < P.HARD_CLEARANCE_M
    vps = P.plan_viewpoints(scores, feats, ranges, P.INITIAL_VIEWPOINTS, [], obstacles=obst, trav=trav)
    assert all(math.hypot(v.x, v.y) < 1e-6 for v in vps) or not vps    # nothing that needs a walk
    assert P.relocation_target(trav, [(0.0, 0.0)]) is None


def test_relocation_target_is_reachable_open_and_away_from_earlier_areas():
    raw = np.concatenate([room(-3, 4, -3, 3), wall((-0.6, 0.55), (1.4, 0.55))])
    obst = P.obstacle_set(raw)
    ranges, _, _ = survey_like(obst)
    trav = P.Traversability(obst, ranges)
    t = P.relocation_target(trav, [(0.0, 0.0)])
    assert t is not None and 0.8 <= math.hypot(t["x"], t["y"]) <= 2.0
    assert float(np.min(np.hypot(raw[:, 0] - t["x"], raw[:, 1] - t["y"]))) >= P.CLEARANCE_M - QUANT
    assert P.route_min_clearance((0, 0), t["route"], raw) >= min(trav.escape_floor(), trav.start_clr) - QUANT
    t2 = P.relocation_target(trav, [(0.0, 0.0), (t["x"], t["y"])])
    assert t2 is None or math.hypot(t2["x"] - t["x"], t2["y"] - t["y"]) >= 1.0


def test_dense_obstacles_survive_planning_input():
    """A thin object must not vanish from the planning input (live 181651Z: random subsample kept 1 of 77)."""
    rng = np.random.default_rng(0)
    raw = np.concatenate([rng.normal([0, 3], 0.01, (200000, 2)), wall((0.5, 0.45), (0.5, 0.65), 0.002)])
    obst = P.obstacle_set(raw)
    assert np.min(np.hypot(obst[:, 0] - 0.5, obst[:, 1] - 0.55)) < 0.05


SESSIONS = sorted(glob.glob(os.path.join(HERE, "testdata", "sessions", "2026*")))


@pytest.mark.parametrize("sdir", SESSIONS, ids=[os.path.basename(s) for s in SESSIONS])
def test_recorded_sessions_replan_valid_collision_free(sdir):
    """The four live sessions whose plans were empty or short: the fixed planner gives >= MIN_PLANNED safe
    views (24 fit + 12 heldout requested) on the recorded survey, checked against the recorded obstacles."""
    sv = json.load(open(os.path.join(sdir, "survey.json")))
    obst = np.load(os.path.join(sdir, "obstacles_voxel.npy")).astype(float)
    ranges = P.scan_from_cloud(obst)
    trav = P.Traversability(obst, ranges)
    vps = P.plan_viewpoints(sv["scores"], sv["features"], ranges, P.INITIAL_VIEWPOINTS, [], obstacles=obst, trav=trav)
    assert len(vps) == P.INITIAL_VIEWPOINTS
    assert sum(v.split == "heldout" for v in vps) == P.INITIAL_VIEWPOINTS // 3
    check_plan(vps, trav, obst)
    assert P.relocation_target(trav, [(0.0, 0.0)]) is not None


def test_swept_check_overrides_relaxed_zone():
    """A fresh return inside the body's sweep blocks the request even where the start zone relaxes clearance."""
    pts = np.array([[0.6, 0.0]])
    assert P.swept_collision(pts, (0, 0, 0), {"kind": "walk", "args": {"m": 0.3}}) == 1
    assert P.swept_collision(pts, (0, 0, math.pi / 2), {"kind": "walk", "args": {"m": 0.3}}) == 0
    assert P.swept_collision(np.array([[0.3, 0.2]]), (0, 0, 0), {"kind": "turn", "args": {"rad": 1.0}}) == 1
    assert P.swept_collision(np.array([[-0.5, 0.0]]), (0, 0, 0), {"kind": "backup", "args": {"m": 0.3}}) == 1
    # a fresh observation inside the start zone removes the cell from the route search as well
    raw = np.concatenate([room(-3, 3, -3, 3), wall((-2, 0.55), (2, 0.55))])
    obst = P.obstacle_set(raw)
    ranges, _, _ = survey_like(obst)
    before = P.Traversability(obst, ranges)
    assert before.reachable(0.3, -0.3)
    fresh = P.obstacle_set(np.concatenate([raw, wall((0.1, -0.35), (0.5, -0.35), 0.02)]))
    after = P.Traversability(fresh, ranges)
    assert not after.reachable(0.3, -0.3)
