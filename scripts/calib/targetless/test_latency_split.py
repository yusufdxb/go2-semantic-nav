"""latency_split on synthetic per-turn yaw segments (8 bounded turns, odd fit / even heldout)."""

import json
import math

import cv2
import latency_from_capture as lfc
import latency_split as ls
import numpy as np
import pytest
import synth_capture as sc

W, H, FX = 320, 240, 260.0
CX, CY = (W - 1) / 2, (H - 1) / 2
FPS = 15.0
RES = 0.003


def _pano(seed=0):
    noise = np.random.default_rng(seed).integers(0, 255, (H, int(round(2 * math.pi / RES)))).astype(np.uint8)
    return cv2.normalize(cv2.GaussianBlur(noise, (0, 0), 2.0), None, 0, 255, cv2.NORM_MINMAX)


def _turn(root, name, lag_s, sign, rad=0.6, dur=2.0, pad=0.5, start_heading=0.0):
    """One bounded turn of `rad` (smooth, raised-cosine rate) with `pad` s still before and after."""
    pano = _pano()
    alpha = np.arctan((np.arange(W) - CX) / FX)
    map_y = np.repeat(np.arange(H, dtype=np.float32)[:, None], W, axis=1)

    def heading(t):
        s = np.clip((t - pad) / dur, 0, 1)
        return start_heading + sign * rad * (s - np.sin(2 * math.pi * s) / (2 * math.pi))

    def rate(t):
        s = (t - pad) / dur
        return sign * rad / dur * (1 - math.cos(2 * math.pi * s)) if 0 <= s <= 1 else 0.0

    total = dur + 2 * pad
    frames = []
    for i in range(int(total * FPS)):
        t = i / FPS
        az = (heading(t) - alpha) % (2 * math.pi)
        img = cv2.remap(pano, np.repeat((az / RES).astype(np.float32)[None, :], H, axis=0), map_y,
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        frames.append((int(round((t + lag_s) * 1e9)) + 10**12, cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)))
    odom = [(int(round(t * 1e9)) + 10**12, sc.pose(yaw=float(heading(t))), rate(t))
            for t in np.arange(-0.3, total + 0.3, 0.01)]
    meta = {"latency_s": 0.05, "intrinsics": sc.intrinsics_dict(W, H, FX, FX, CX, CY),
            "extrinsics": sc.extrinsics_dict([0.3, 0, 0], sc.OPTICAL_RPY)}
    sc.write_segment(root / "capture", name, meta, frames, (), odom)


def _session(tmp_path, lags):
    for i, lag in enumerate(lags, start=1):
        _turn(tmp_path, f"yaw_t{i}", lag, +1 if i % 2 else -1)
    return tmp_path


@pytest.fixture(scope="module")
def consistent(tmp_path_factory):
    return _session(tmp_path_factory.mktemp("lat"), [0.08] * 8)


def test_consistent_lag_passes(consistent):
    assert ls.main(["--session", str(consistent)]) == 0
    rep = json.loads((consistent / "results/latency/report.json").read_text())
    assert rep["L1"] and rep["L2"] and rep["status"] == "PASS"
    assert rep["fit"]["turns"] == ["yaw_t1", "yaw_t3", "yaw_t5", "yaw_t7"]
    assert rep["heldout"]["turns"] == ["yaw_t2", "yaw_t4", "yaw_t6", "yaw_t8"]
    assert rep["fit"]["lag_s"] == pytest.approx(0.08, abs=0.01)
    assert rep["recommended_latency_s"] == pytest.approx(0.13, abs=0.01)
    assert rep["absolute_accuracy"] == "not measurable without external ground truth"


def test_heldout_lag_differs_fails_l2(tmp_path):
    _session(tmp_path, [0.08, 0.14] * 4)  # heldout turns stamped 60 ms later
    assert ls.main(["--session", str(tmp_path)]) == 2
    rep = json.loads((tmp_path / "results/latency/report.json").read_text())
    assert rep["L1"] and not rep["L2"]
    assert rep["lag_diff_s"] == pytest.approx(0.06, abs=0.012)


def test_missing_turn_fails(tmp_path):
    for i in range(1, 8):
        _turn(tmp_path, f"yaw_t{i}", 0.05, 1)
    assert ls.main(["--session", str(tmp_path)]) == 2


def test_pooled_lag_matches_single_segment_tool():
    t = np.arange(0, 8, 1 / FPS)
    r = np.sin(2 * math.pi * 0.4 * t)
    to = np.arange(-0.3, 8.3, 0.01)
    ro = np.sin(2 * math.pi * 0.4 * (to + 0.07))
    a = lfc.best_lag(t, r, to, ro, 0.5, 0.005)[:2]
    b = ls.pooled_best_lag([(t, r, to, ro)])
    assert b == pytest.approx(a, abs=1e-9)


def test_slow_padded_turns_fail_l1_rate_gate(tmp_path):
    # 0.6 rad over 3 s with 0.8 s still padding: pooled odom yaw-rate RMS ~0.19 < 0.2 rad/s
    for i in range(1, 9):
        _turn(tmp_path, f"yaw_t{i}", 0.08, +1 if i % 2 else -1, dur=3.0, pad=0.8)
    assert ls.main(["--session", str(tmp_path)]) == 2
    rep = json.loads((tmp_path / "results/latency/report.json").read_text())
    assert not rep["L1"] and rep["fit"]["gates"]["rate_rms"] is False
