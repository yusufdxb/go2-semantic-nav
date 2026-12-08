"""Targetless tools on synthetic multi-view sessions with a known camera pose.

Synthetic only: ray-cast boxes, a dense simulated LiDAR and noise-free odometry. These tests show
the tools recover known answers and refuse when the data cannot support an answer; they say nothing
about the real GO2 camera, the L1 LiDAR's density or real image clutter.
"""

import json
import math
import shutil

import calibrate as cal
import common as cm
import cv2
import evaluate_heldout as eh
import numpy as np
import pytest
import rotation_from_motion as r1
import synth_capture as sc
import synth_session as ss
from common import cio

RICH = [(float(x), float(y), float(t)) for x, y, t in
        np.column_stack([np.random.default_rng(7).uniform(-0.8, 0.9, 18), np.random.default_rng(8).uniform(-0.8, 0.8, 18),
                         np.random.default_rng(9).uniform(-math.pi, math.pi, 18)])]


def _cal(session, *extra):
    return cal.main(["--session", str(session), "--intrinsics", str(session / "intr.yaml"),
                     "--nominal-extrinsics", str(session / "nominal.yaml"), *extra])


def _report(session, stage="calibrate"):
    return json.loads((session / "results" / stage / "report.json").read_text())


# ------------------------------------------------------------------ R1
def test_r1_recovers_camera_rotation(tmp_path):
    root = ss.make_session(tmp_path, robots=ss.DIVERSE[:1])
    cam = cio.load_camera_model(str(root / "intr.yaml"))
    rep = r1.estimate(root / "capture", cm.moving_segments(root), cam, 0.0, ss.NOMINAL_XYZ, ss.NOMINAL_RPY)
    assert rep["status"] == "OK" and rep["weak_axes"] == []
    assert rep["n_turn"] >= 3 and rep["n_walk"] >= 1
    assert cm.rot_angle_deg(np.array(rep["R"]), ss.true_pose().R) < 0.75


def test_r1_turns_only_leave_yaw_unobservable(tmp_path):
    root = ss.make_session(tmp_path, robots=ss.DIVERSE[:1])
    shutil.rmtree(root / "capture" / "move_walk")
    cam = cio.load_camera_model(str(root / "intr.yaml"))
    rep = r1.estimate(root / "capture", cm.moving_segments(root), cam, 0.0, ss.NOMINAL_XYZ, ss.NOMINAL_RPY)
    assert rep["weak_axes"] == ["yaw"] and rep["status"] == "INSUFFICIENT"


def test_r1_refuses_inconsistent_pairs():
    rng = np.random.default_rng(1)
    a = rng.normal(size=(6, 3))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = rng.normal(size=(6, 3))  # unrelated camera vectors: no rotation maps b onto a
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    x, _ = r1.wahba(a, b, np.ones(6))
    resid = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", a, b @ x.T), -1, 1)))
    assert np.median(resid) > r1.R1_MAX_RESIDUAL_DEG


# ------------------------------------------------------------------ E1 + H1-H3, rich scene
@pytest.fixture(scope="module")
def rich(tmp_path_factory):
    root = ss.make_session(tmp_path_factory.mktemp("rich"), robots=RICH, boxes=sc.RICH_BOXES, n_clouds=4)
    calls, phase = [], {"eval": False}
    real_prepare, real_run = cm.prepare_viewpoint, eh.run

    def spy_prepare(capture_root, name, *a, **k):
        calls.append((name, phase["eval"]))
        return real_prepare(capture_root, name, *a, **k)

    def spy_run(*a, **k):
        phase["eval"] = True
        return real_run(*a, **k)

    mp = pytest.MonkeyPatch()
    mp.setattr(cm, "prepare_viewpoint", spy_prepare)
    mp.setattr(eh, "run", spy_run)
    try:
        rc = _cal(root)
    finally:
        mp.undo()
    return root, rc, calls


def test_calibrate_recovers_known_offset(rich):
    """12 fit / 6 held-out viewpoints: the fit lands near the truth, every axis is observable, H1 and H2
    pass. H3's bootstrap bar (0.3 deg) is NOT reached with 12 synthetic fit viewpoints (spread 0.3 to
    0.5 deg), so the honest status here is PASS or INSUFFICIENT-for-H3-only, never FAIL."""
    root, rc, _ = rich
    rep = _report(root)
    fitted = cm.Pose.from_xyz_rpy(rep["fitted"]["xyz"], rep["fitted"]["rpy"])
    gap = cm.pose_gap(ss.true_pose(), fitted)
    assert gap["rot_deg"] < 0.4 and gap["trans_m"] < 0.012
    nominal_gap = cm.pose_gap(ss.true_pose(), cm.Pose.from_xyz_rpy(ss.NOMINAL_XYZ, ss.NOMINAL_RPY))
    assert nominal_gap["rot_deg"] > 3.0  # the fit really moved
    for a in cm.AXES:
        assert rep["per_axis"][a]["contrast_px"] >= 3 * rep["per_axis"][a]["se_px"], a
    assert rep["heldout"]["H1"]["pass"] and rep["heldout"]["H2"]["pass"]
    assert rep["heldout"]["H2"]["median_px"] < 0.2 * rep["heldout"]["H2"]["nominal_median_px"]
    assert max(s["gap_to_best"]["rot_deg"] for s in rep["starts"]) < 0.3  # the six starts agree
    assert rep["absolute_accuracy"] == "not measurable without external ground truth"
    assert len(rep["starts"]) == 6 and rep["starts"][0]["start"] == "r1"
    assert "rot_deg" in rep["r1_vs_e1"] and "label" in rep["vs_pole_candidate"]
    out_yaml = root / "results" / "calibrate" / "front_camera_extrinsics.yaml"
    if rep["status"] == "PASS":
        assert rc == 0 and cio.load_extrinsics(str(out_yaml)).nominal is False
    else:
        assert rc == 4 and rep["status"] == "INSUFFICIENT" and not out_yaml.exists()
        assert rep["reasons"] == ["H3 failed (unstable fits)"] and rep["weak_axes"]


def test_pass_branch_writes_yaml_only_on_pass(tmp_path, monkeypatch):
    """Force H3 and observability to pass on a small session: PASS writes nominal: false; a later
    non-PASS run removes the stale file."""
    root = ss.make_session(tmp_path, robots=ss.DIVERSE, moving=False, n_clouds=3)
    real_contrasts = cal.contrasts

    def all_observable(vps, p):
        out = real_contrasts(vps, p)
        for v in out.values():
            v["observable"] = True
        return out

    monkeypatch.setattr(cal, "contrasts", all_observable)
    monkeypatch.setattr(cal, "h3", lambda results, boot: {"pass": True, "stable": True, "ambiguous": False})
    rc = _cal(root)
    rep = _report(root)
    out_yaml = root / "results" / "calibrate" / "front_camera_extrinsics.yaml"
    assert rc == 0 and rep["status"] == "PASS"
    ext = cio.load_extrinsics(str(out_yaml))
    assert ext.nominal is False and ext.parent_frame == "base_link"
    np.testing.assert_allclose(ext.xyz, rep["fitted"]["xyz"], atol=1e-5)
    monkeypatch.setattr(cal, "h3", lambda results, boot: {"pass": False, "stable": False, "ambiguous": True})
    assert _cal(root) == 4 and not out_yaml.exists()


def test_heldout_never_enters_the_fit(rich):
    root, _, calls = rich
    split = cm.read_split(root)
    heldout = set(cm.names_with(split, "heldout"))
    assert len(heldout) == 6
    rep = _report(root)
    assert not heldout & set(rep["fit_viewpoints"])
    fit_phase = [n for n, in_eval in calls if not in_eval]
    eval_phase = [n for n, in_eval in calls if in_eval]
    assert fit_phase and not heldout & set(fit_phase)
    assert set(eval_phase) == heldout


def test_fit_is_unchanged_when_heldout_data_is_replaced(tmp_path):
    """Swap every held-out image for noise: the fit section of the report must be bit-identical."""
    a = ss.make_session(tmp_path / "a", robots=ss.DIVERSE, moving=False, n_clouds=3)
    b = tmp_path / "b"
    shutil.copytree(a, b)
    rng = np.random.default_rng(0)
    for name in cm.names_with(cm.read_split(b), "heldout"):
        for f in (b / "capture" / name / "frames").glob("*.jpg"):
            cv2.imwrite(str(f), rng.integers(0, 255, (360, 640, 3), dtype=np.uint8))
    _cal(a)
    _cal(b)
    ra, rb = _report(a), _report(b)
    for key in ("fitted", "fitted_score", "starts", "bootstrap_fits", "H3", "observability", "fit_viewpoints"):
        assert ra[key] == rb[key], key
    assert ra["heldout"]["H2"]["median_px"] != rb["heldout"]["H2"]["median_px"]


# ------------------------------------------------------------------ refusals
POLES = [((4.5, -8.0, -4.0), (4.7, 8.0, 5.0), 200)] + [
    ((x, y, -4.0), (x + 0.12, y + 0.12, 5.0), 40 + 15 * i)
    for i, (x, y) in enumerate([(1.6, -0.9), (2.2, 0.3), (2.9, -0.2), (1.9, 1.0), (3.4, 0.8), (2.6, -1.2)])]


def test_no_view_diversity_is_insufficient_with_the_right_axis(tmp_path):
    """Tall poles only, one robot pose: every edge is vertical, so a height shift (z) cannot be seen.
    (Pitch keeps a little contrast through keystone tilt of off-centre poles.)"""
    robots = [(0.0, 0.0, 0.0)] * 6
    root = ss.make_session(tmp_path, robots=robots, boxes=POLES, moving=False, n_clouds=3)
    rc = _cal(root)
    rep = _report(root)
    assert rc == 4 and rep["status"] == "INSUFFICIENT"
    assert "z" in rep["weak_axes"]
    assert not (root / "results" / "calibrate" / "front_camera_extrinsics.yaml").exists()
    assert _cal(root, "--final") == 2 and _report(root)["status"] == "FAIL"


def test_featureless_scene_fails_h1(tmp_path):
    """Geometry but no image edges (every surface the background shade): H1 has no power and fails."""
    flat = [(lo, hi, 235) for lo, hi, _ in sc.ROOM_BOXES]
    root = ss.make_session(tmp_path, robots=ss.DIVERSE, boxes=flat, moving=False)
    cio.write_yaml(root / "true.yaml", sc.extrinsics_dict(*ss.true_pose().xyz_rpy()))
    rc = eh.main(["--session", str(root), "--intrinsics", str(root / "intr.yaml"), "--extrinsics",
                  str(root / "true.yaml"), "--nominal-extrinsics", str(root / "nominal.yaml")])
    rep = _report(root, "evaluate")
    assert rc == 2 and rep["status"] == "FAIL"
    assert not rep["H1"]["pass"] and rep["H1"]["min_fraction"] < 0.95
    assert len(rep["heldout_viewpoints"]) == 3


def test_too_few_heldout_viewpoints_is_insufficient(tmp_path):
    root = ss.make_session(tmp_path, robots=ss.DIVERSE[:4], moving=False)  # 1 heldout
    cio.write_yaml(root / "true.yaml", sc.extrinsics_dict(*ss.true_pose().xyz_rpy()))
    rc = eh.main(["--session", str(root), "--intrinsics", str(root / "intr.yaml"), "--extrinsics",
                  str(root / "true.yaml"), "--nominal-extrinsics", str(root / "nominal.yaml")])
    assert rc == 4 and _report(root, "evaluate")["status"] == "INSUFFICIENT"
