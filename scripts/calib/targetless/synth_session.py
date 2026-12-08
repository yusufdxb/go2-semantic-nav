"""Synthetic multi-view sessions for the targetless tests (split.json + capture/<segment>)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import capture_io as cio
import synth_capture as sc

CAM = sc.intrinsics_dict(640, 360, 320.0, 320.0, 319.5, 179.5, d=(-0.05, 0.01, 0.0, 0.0, 0.0))
WIDE_CAM = sc.intrinsics_dict(640, 360, 230.0, 230.0, 319.5, 179.5, d=(-0.02, 0.0, 0.0, 0.0, 0.0))
NOMINAL_XYZ = [0.32, 0.0, 0.03]
NOMINAL_RPY = list(sc.OPTICAL_RPY)
# truth = nominal moved by base-frame offsets (dx, dy, dz, droll, dpitch, dyaw)
TRUE_OFFSET = (0.015, -0.01, 0.02, math.radians(1.5), math.radians(-2.0), math.radians(2.5))

# robot poses (x, y, yaw) in the room, in planning order; every third from the 2nd is heldout
DIVERSE = [(0.0, 0.0, 0.0), (0.3, -0.2, 0.35), (-0.2, 0.3, -0.3), (0.2, 0.4, 0.7), (-0.3, -0.4, -0.6),
           (0.5, 0.1, 0.15), (0.0, 0.5, 1.3), (-0.4, 0.0, 2.2), (0.1, -0.3, -1.2)]


def true_pose():
    import common as cm

    return cm.Pose.from_xyz_rpy(NOMINAL_XYZ, NOMINAL_RPY).moved(TRUE_OFFSET)


def split_labels(n: int) -> list[str]:
    """Registered rule: ordered by planning time, every third viewpoint is heldout, starting with the second."""
    return ["heldout" if i % 3 == 1 else "fit" for i in range(n)]


def make_session(root, robots=DIVERSE, boxes=sc.ROOM_BOXES, moving=True, n_clouds=8, cam=CAM) -> Path:
    root = Path(root)
    (root / "capture").mkdir(parents=True, exist_ok=True)
    xyz, rpy = true_pose().xyz_rpy()
    split = {}
    for i, (robot, label) in enumerate(zip(robots, split_labels(len(robots)))):
        name = f"vp{i:02d}"
        split[name] = label
        sc.static_viewpoint(root / "capture", name, cam, xyz, rpy, robot, boxes, seed=10 * i, n_clouds=n_clouds)
    (root / "split.json").write_text(json.dumps(split, indent=1))
    if moving:
        turn = [(0.0, 0.0, 0.05 * k) for k in range(13)]
        walk = [(0.1 * k, 0.0, 0.0) for k in range(8)]
        side = [(0.0, 0.0, 1.6 - 0.05 * k) for k in range(13)]
        sc.moving_segment(root / "capture", "move_turn", cam, xyz, rpy, turn, boxes)
        sc.moving_segment(root / "capture", "move_walk", cam, xyz, rpy, walk, boxes)
        sc.moving_segment(root / "capture", "move_turn2", cam, xyz, rpy, side, boxes)
    cio.write_yaml(root / "intr.yaml", cam)
    cio.write_yaml(root / "nominal.yaml", sc.extrinsics_dict(NOMINAL_XYZ, NOMINAL_RPY, nominal=True))
    return root
