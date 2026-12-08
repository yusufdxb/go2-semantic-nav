"""The session layout the autonomous runner (scripts/autolab) writes is the one these tools read."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import common as cm
import synth_session as ss

HERE = Path(__file__).resolve().parent


def _runner_layout(root: Path) -> dict:
    """Rewrite a synthetic session into the runner's layout: list-form split.json with a latency block,
    scene_move_* moving segments, one fit viewpoint marked invalid."""
    old = json.loads((root / "split.json").read_text())
    vps = []
    for i, (name, label) in enumerate(old.items(), start=1):
        vps.append({"id": f"V{i:02d}", "index": i, "split": label, "static_segment": name,
                    "moving_segment": f"scene_move_V{i:02d}", "valid": True})
    bad = next(v for v in vps if v["split"] == "fit")
    bad["valid"] = False
    (root / "split.json").write_text(json.dumps({"viewpoints": vps, "latency": {"sequences": [], "active_sequence": None}}))
    for p in (root / "capture").glob("move_*"):
        p.rename(p.with_name("scene_" + p.name))
    return {"old": old, "invalid": bad["static_segment"]}


def test_runner_split_and_moving_segments(tmp_path):
    root = ss.make_session(tmp_path / "s", n_clouds=2)
    info = _runner_layout(root)
    split = cm.read_split(root)
    assert info["invalid"] not in split                      # invalid views are dropped, never relabelled
    for name, label in split.items():
        assert info["old"][name] == label                      # labels survive unchanged
    assert set(cm.names_with(split, "heldout")) == {n for n, lab in info["old"].items() if lab == "heldout"}
    assert cm.moving_segments(root) and all(n.startswith("scene_move_") for n in cm.moving_segments(root))


def test_calibrate_runs_on_runner_layout(tmp_path):
    root = ss.make_session(tmp_path / "s", n_clouds=2)
    _runner_layout(root)
    r = subprocess.run([sys.executable, str(HERE / "calibrate.py"), "--session", str(root),
                        "--intrinsics", str(root / "intr.yaml")], capture_output=True, text=True, timeout=900)
    assert r.returncode in (0, 2, 4), r.stdout[-2000:] + r.stderr[-2000:]
    rep = json.loads((root / "results" / "calibrate" / "report.json").read_text())
    assert rep["status"] in ("PASS", "FAIL", "INSUFFICIENT")


def test_latency_split_takes_runner_segment_names(tmp_path):
    root = tmp_path / "s"
    (root / "capture").mkdir(parents=True)
    names = [f"yaw_T{i:02d}" for i in range(9, 17)]             # a repeat sequence keeps counting
    r = subprocess.run([sys.executable, str(HERE / "latency_split.py"), "--session", str(root), "--segments", *names],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 2
    rep = json.loads((root / "results" / "latency" / "report.json").read_text())
    assert list(rep["split"]) == names
    assert [rep["split"][n] for n in names] == ["fit", "heldout"] * 4
    r = subprocess.run([sys.executable, str(HERE / "latency_split.py"), "--session", str(root), "--segments", *names[:7]],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 64
    shutil.rmtree(root)
