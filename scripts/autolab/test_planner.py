"""Unit tests for the pure planner and segment validity checks (no ROS, no robot)."""
import math
import os

import numpy as np
import pytest

import planner as P
import segments as S


def test_registered_constants_pinned():
    assert P.N_HEADINGS == 8 and P.STATIC_SECONDS == 4.0
    assert P.LATENCY_TURNS == 8 and P.LATENCY_TURN_RAD == 0.6 and P.LATENCY_EXTRA_SEQUENCES == 2
    assert P.MIN_HELDOUT == 3 and P.MAX_REPLAN_ROUNDS == 3 and P.MAX_VIEWS_PER_ROUND == 6
    assert P.LATENCY_SEGMENT_FMT.format(3) == "yaw_T03"
    assert P.TURN_MAX_RAD == pytest.approx(math.pi / 2) and (P.WALK_MIN_M, P.WALK_MAX_M) == (0.10, 1.0)
    assert P.GEOFENCE_M == 2.5


def test_split_rule_every_third_from_second():
    labels = [P.split_label(i) for i in range(1, P.INITIAL_VIEWPOINTS + 1)]
    assert [i for i, l in enumerate(labels, 1) if l == "heldout"] [:4] == [2, 5, 8, 11]
    assert sum(l == "heldout" for l in labels[: P.INITIAL_VIEWPOINTS]) == P.INITIAL_VIEWPOINTS // 3 >= P.MIN_HELDOUT
    with pytest.raises(ValueError):
        P.split_label(0)


def test_latency_sequence():
    t = P.latency_turn_sequence(0)
    assert [x["rad"] for x in t] == [0.6, -0.6] * 4
    assert [x["split"] for x in t] == ["fit", "heldout"] * 4
    assert [x["segment"] for x in t] == [f"yaw_T{i:02d}" for i in range(1, 9)]
    # pre-turn yaw makes a repeated turn sweep the same arc: start + rad alternates between 0 and 0.6
    assert all(math.isclose(x["start_rel_yaw"] + x["rad"], 0.6 if x["rad"] > 0 else 0.0) for x in t)
    t2 = P.latency_turn_sequence(1)
    assert t2[0]["segment"] == "yaw_T09" and t2[-1]["segment"] == "yaw_T16"


def test_chunks_respect_server_limits():
    for d in np.linspace(-math.pi, math.pi, 37):
        c = P.turn_chunks(d)
        assert all(abs(x) <= P.TURN_MAX_RAD + 1e-9 for x in c)
        assert math.isclose(sum(c), P.wrap(d), abs_tol=1e-9) or abs(P.wrap(d)) < 0.03
    for m in (0.05, 0.1, 0.99, 1.0, 1.7, 2.3):
        c = P.walk_chunks(m)
        assert c == [] if m < 0.1 else (all(0.1 <= x <= 1.0 for x in c) and math.isclose(sum(c), m))


def room_ranges():
    pts = []
    for x in np.arange(-3, 3.6, 0.05):
        pts += [[x, -2.9], [x, 3.1]]
    for y in np.arange(-2.9, 3.1, 0.05):
        pts += [[-3, y], [3.6, y]]
    for t in np.arange(-0.25, 0.25, 0.05):
        pts += [[1.9 + t, 0.55], [1.9 + t, 1.05], [1.65, 0.8 + t], [2.15, 0.8 + t]]
    xy = np.array(pts)
    return xy, P.scan_from_cloud(xy)


def survey_fixture():
    xy, ranges = room_ranges()
    feats = []
    for k, h in enumerate(P.survey_headings()):
        f = {"edge_density": 0.1 + 0.05 * k, "texture": 0.5, "lateral_spread": 0.3 + 0.05 * k}
        f.update(P.lidar_features(ranges, h))
        feats.append(f)
    return xy, ranges, feats, P.score_headings(feats)


def test_score_headings_normalised_and_ordered():
    s = P.score_headings([{"edge_density": 0.1, "texture": 0.1, "discontinuities": 0, "range_spread": 0.1},
                          {"edge_density": 0.5, "texture": 0.9, "discontinuities": 9, "range_spread": 2.0}])
    assert s == [0.0, 1.0]
    f = P.image_features(np.tile(np.array([0, 0, 255, 255] * 40, np.uint8), (120, 1)))
    assert f["edge_density"] > 0.5 and f["lateral_spread"] == 1.0
    assert P.image_features(np.full((120, 160), 128, np.uint8))["edge_density"] == 0.0


def test_plan_viewpoints_geofence_free_space_split_deterministic():
    xy, ranges, feats, scores = survey_fixture()
    a = P.plan_viewpoints(scores, feats, ranges, P.INITIAL_VIEWPOINTS, [], obstacles=xy)
    b = P.plan_viewpoints(scores, feats, ranges, P.INITIAL_VIEWPOINTS, [], obstacles=xy)
    assert [v.to_dict() for v in a] == [v.to_dict() for v in b]
    assert len(a) == P.INITIAL_VIEWPOINTS
    assert [v.split for v in a].count("heldout") == P.INITIAL_VIEWPOINTS // 3 >= P.MIN_HELDOUT
    for v in a:
        assert math.hypot(v.x, v.y) <= P.GEOFENCE_M - P.GEOFENCE_MARGIN_M + 1e-9
        assert v.split == P.split_label(v.index)
        d = np.min(np.hypot(xy[:, 0] - v.x, xy[:, 1] - v.y))
        assert d > P.CLEARANCE_M   # candidates keep clearance to every obstacle point
    # re-plan continues the global index; earlier assignments never change
    more = P.plan_viewpoints(scores, feats, ranges, 6, a, round_no=1, weak_axes=["z"], obstacles=xy)
    k = P.INITIAL_VIEWPOINTS + 1
    assert [v.index for v in more] == list(range(k, k + 6))
    assert [v.split for v in more] == [P.split_label(i) for i in range(k, k + 6)]


def test_weak_axes_steer_the_replan():
    """A re-plan for weak axes adds more information on those axes than a plain re-plan of the same size."""
    xy, ranges, feats, scores = survey_fixture()
    base = P.plan_viewpoints(scores, feats, ranges, 9, [], obstacles=xy)
    struct = P.structure_points(xy)
    w = P.point_weights(struct, scores)

    def info(vps):
        I = np.zeros((6, 6))
        for v in vps:
            I += P.view_information(struct, w, v.x, v.y, v.yaw)[0]
        return np.diag(I)
    for axes in (["z", "pitch"], ["yaw"], ["roll"]):
        plain = P.plan_viewpoints(scores, feats, ranges, 6, base, round_no=1, obstacles=xy)
        weak = P.plan_viewpoints(scores, feats, ranges, 6, base, round_no=1, weak_axes=axes, obstacles=xy)
        assert {v.aim for v in weak} == {"weak:" + ",".join(axes)}
        idx = [P.AXIS_INDEX[a] for a in axes]
        assert sum(info(weak)[i] / info(plain)[i] for i in idx) / len(idx) >= 1.0


def test_legs_to_reaches_target_within_limits():
    xy, ranges, feats, scores = survey_fixture()
    vps = P.plan_viewpoints(scores, feats, ranges, 9, [], obstacles=xy)
    pose = (0.0, 0.0, 0.0)
    for v in vps:
        trav = P.Traversability(xy, ranges, start=pose[:2])
        reqs = P.legs_to(pose, v, xy, trav=trav)
        for r in reqs:
            if r["kind"] == "turn":
                assert abs(r["args"]["rad"]) <= P.TURN_MAX_RAD + 1e-9
            else:
                assert P.WALK_MIN_M - 1e-9 <= r["args"]["m"] <= P.WALK_MAX_M + 1e-9
        end = P.predicted_end(pose, reqs)
        assert math.hypot(end[0] - v.x, end[1] - v.y) < P.ARRIVE_M + 1e-6   # the registered arrival tolerance
        assert abs(P.wrap(end[2] - v.yaw)) < 0.03 + 1e-6
        pose = end


def test_path_clear():
    obst = np.array([[1.0, 0.0]])
    assert not P.path_clear((0, 0), (2, 0), obst, 0.3)
    assert P.path_clear((0, 0), (0, 2), obst, 0.3)


def _seg(tmp_path, n_f=60, n_c=40, n_o=200, moved=0.0, img=None):
    d = tmp_path / "scene_V01"
    (d / "frames").mkdir(parents=True)
    (d / "clouds").mkdir()
    import cv2
    cv2.imwrite(str(d / "frames" / "f.jpg"), img if img is not None else
                ((np.random.default_rng(0).random((120, 160)) < 0.4) * 255).astype(np.uint8))
    t0 = 1_700_000_000_000_000_000
    (d / "frames.csv").write_text("stamp_ns,file,width,height\n" + "".join(
        f"{t0 + i * 66_000_000},frames/f.jpg,160,120\n" for i in range(n_f)))
    (d / "clouds.csv").write_text("stamp_ns,file,frame_id,n_points\n" + "".join(
        f"{t0 + i * 100_000_000},clouds/c.npy,odom,10\n" for i in range(n_c)))
    (d / "odom.csv").write_text("stamp_ns,x,y,z,qx,qy,qz,qw,wz\n" + "".join(
        f"{t0 + i * 20_000_000},{moved * i / max(1, n_o - 1)},0,0.3,0,0,0,1,0\n" for i in range(n_o)))
    (d / "meta.yaml").write_text("segment: scene\n")
    return str(d)


def test_validate_segment(tmp_path):
    assert S.validate(_seg(tmp_path), "static")["ok"]


def test_validate_flags_missing_blur_and_motion(tmp_path):
    v = S.validate(_seg(tmp_path / "a", n_f=0), "static")
    assert not v["ok"] and any("frames 0" in r for r in v["reasons"])
    v = S.validate(_seg(tmp_path / "b", img=np.full((120, 160), 90, np.uint8)), "static")
    assert any("blurred" in r for r in v["reasons"])
    v = S.validate(_seg(tmp_path / "c", moved=0.3), "static")
    assert any("not still" in r for r in v["reasons"])
    assert S.validate(_seg(tmp_path / "d", moved=0.3), "moving")["ok"]


def test_set_aside_never_overwrites(tmp_path):
    d = tmp_path / "scene_V01"
    d.mkdir()
    assert S.set_aside(str(d)).endswith(".attempt1")
    d.mkdir()
    assert S.set_aside(str(d)).endswith(".attempt2")
    assert S.set_aside(str(d)) is None
    assert sorted(os.listdir(tmp_path)) == ["scene_V01.attempt1", "scene_V01.attempt2"]
