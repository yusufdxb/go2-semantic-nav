"""Shared pieces of the targetless calibration tools: registered constants, session layout,
viewpoint preparation, the E1 objective and pose algebra.

Registered constants (docs/preregistration/targetless-calibration.md) live here and are
pinned by test_targetless_constants.py. Do not change them after the first session.

Session layout (docs/autonomous_lab.md):

    <session>/split.json            {"<viewpoint>": "fit" | "heldout", ...}
                                    (a top-level "viewpoints" object with the same mapping is also accepted)
    <session>/capture/<viewpoint>/  static segment, capture_io format, one per viewpoint
    <session>/capture/move_<...>/   moving segments (walks, turns) for R1 only
    <session>/capture/yaw_t<i>/     latency turns i = 1..8 (odd fit, even heldout); repeats yaw_r<r>_t<i>
    <session>/results/<stage>/      reports
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_CALIB = Path(__file__).resolve().parents[1]
if str(_CALIB) not in sys.path:
    sys.path.insert(0, str(_CALIB))

import capture_io as cio  # noqa: E402

# ---------------------------------------------------------------- registered (pre-registration, pinned)
RNG_SEED = 20261207
H1_RESAMPLES = 2000
H1_PASS_FRACTION = 0.95
H1_PERTURB_DEG = 1.0
H1_PERTURB_M = 0.03
H1_N_PERTURBATIONS = 12
H2_MAX_MEDIAN_PX = 3.0
H2_MAX_RATIO_TO_NOMINAL = 0.5
TRUNCATION_PX = 20.0
H3_MAX_ROT_DEG = 0.3
H3_MAX_TRANS_M = 0.02
H3_DISTINCT_ROT_DEG = 1.0
H3_DISTINCT_TRANS_M = 0.03
H3_AMBIGUITY_FRACTION = 0.05
H3_N_STARTS = 6
H3_N_BOOTSTRAP_FITS = 5
OBS_CONTRAST_DEG = 1.0
OBS_CONTRAST_M = 0.02
OBS_MIN_SE = 3.0
MIN_HELDOUT_VIEWPOINTS = 3
L2_MAX_LAG_DIFF_S = 0.010
N_LATENCY_TURNS = 8

# ---------------------------------------------------------------- tool constants (not registered; pinned too)
CANNY_LO, CANNY_HI = 40, 120
EDGE_BLUR_PX = 5
MEDIAN_FRAMES = 15
VOXEL_M = 0.01  # dedupe the 4 s accumulation of a static viewpoint
DISC_JUMP_M = 0.3  # a visible return with a return this much farther nearby is a depth discontinuity
DISC_SEARCH_PX = 20  # > NODE_OCCLUSION_WINDOW_PX / 2: drop_occluded clears the background within 10 px of an edge
MIN_DISC_POINTS = 50  # per viewpoint, at the nominal pose
STILL_MAX_M = 0.03  # a static viewpoint whose base moved more than this (or STILL_MAX_DEG) is invalid
STILL_MAX_DEG = 1.0
PERTURBED_START_DEG = 2.0  # four perturbed E1 starts: +-this on every rotation axis, +-PERTURBED_START_M
PERTURBED_START_M = 0.03
CONTRAST_SE_RESAMPLES = 2000
AXES = ("x", "y", "z", "roll", "pitch", "yaw")  # parameter order: base-frame translation, base-frame rotation

ABSOLUTE_ACCURACY = "not measurable without external ground truth"

REPO = Path(__file__).resolve().parents[3]
CONFIG = REPO / "ros2_ws" / "src" / "go2_rgb_lidar" / "config"
NOMINAL_EXTRINSICS = CONFIG / "front_camera_extrinsics_nominal.yaml"
POLE_CANDIDATE = CONFIG / "front_camera_extrinsics_candidate_20261019.yaml"


# ---------------------------------------------------------------- session layout
def read_split(session: Path) -> dict[str, str]:
    with open(Path(session) / "split.json", encoding="utf-8") as f:
        data = json.load(f)
    data = data.get("viewpoints", data)
    if isinstance(data, list):
        # runner layout (scripts/autolab): [{"static_segment", "split", "valid", ...}]; a viewpoint the
        # runner marked invalid (unreachable, bad data) is left out of both sets, never relabelled.
        data = {str(v["static_segment"]): v["split"] for v in data if v.get("valid") is not False}
    out = {}
    for name, label in data.items():
        if label not in ("fit", "heldout"):
            raise ValueError(f"split.json: viewpoint {name!r} has label {label!r} (fit | heldout)")
        out[str(name)] = label
    return out


def names_with(split: dict[str, str], label: str) -> list[str]:
    return [n for n, lab in split.items() if lab == label]


def moving_segments(session: Path) -> list[str]:
    cap = Path(session) / "capture"
    found = list(cap.glob("move_*")) + list(cap.glob("scene_move_*"))   # runner records scene --name move_V07
    return sorted(p.name for p in found if (p / "meta.yaml").exists())


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=_json_default)
    tmp.replace(path)


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


# ---------------------------------------------------------------- pose algebra
@dataclass
class Pose:
    """Camera optical frame in base_link: R (3x3), t (3,)."""

    R: np.ndarray
    t: np.ndarray

    @classmethod
    def from_xyz_rpy(cls, xyz, rpy) -> "Pose":
        return cls(cio.rpy_to_matrix(*rpy), np.asarray(xyz, np.float64))

    @classmethod
    def from_extrinsics(cls, ext) -> "Pose":
        return cls.from_xyz_rpy(ext.xyz, ext.rpy)

    def xyz_rpy(self) -> tuple[list[float], list[float]]:
        return [float(v) for v in self.t], [float(v) for v in cio.matrix_to_rpy(self.R)]

    def moved(self, q) -> "Pose":
        """Apply q = (dx, dy, dz, droll, dpitch, dyaw): base-frame shift and base-frame rotation."""
        q = np.asarray(q, np.float64)
        return Pose(cio.rpy_to_matrix(*q[3:]) @ self.R, self.t + q[:3])

    def as_dict(self) -> dict:
        xyz, rpy = self.xyz_rpy()
        return {"xyz": [round(v, 5) for v in xyz], "rpy": [round(v, 6) for v in rpy]}


def rot_angle_deg(ra: np.ndarray, rb: np.ndarray) -> float:
    c = (np.trace(ra @ rb.T) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def pose_gap(a: Pose, b: Pose) -> dict:
    """Rotation angle (deg), translation (m) and per-axis base-frame differences b relative to a."""
    d = b.R @ a.R.T
    return {"rot_deg": rot_angle_deg(a.R, b.R), "trans_m": float(np.linalg.norm(b.t - a.t)),
            "d_rpy_deg": [math.degrees(v) for v in cio.matrix_to_rpy(d)],
            "d_xyz_cm": [float(v) * 100 for v in (b.t - a.t)]}


def unit_perturbation(axis: int, sign: float) -> np.ndarray:
    q = np.zeros(6)
    q[axis] = sign * (H1_PERTURB_M if axis < 3 else math.radians(H1_PERTURB_DEG))
    return q


# ---------------------------------------------------------------- viewpoints
@dataclass
class Viewpoint:
    name: str
    cam: cio.CameraModel
    dist: np.ndarray  # distance (px) to the nearest Canny edge of the median frame, truncated
    pts_base: np.ndarray  # accumulated static cloud in base_link (voxel-deduplicated)
    n_frames: int
    n_clouds: int
    valid: bool = True
    reason: str = ""
    info: dict = field(default_factory=dict)


def edge_distance(gray_median: np.ndarray) -> np.ndarray:
    import cv2

    g = cv2.GaussianBlur(gray_median, (EDGE_BLUR_PX, EDGE_BLUR_PX), 0)
    edges = cv2.Canny(g, CANNY_LO, CANNY_HI)
    d = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 5)
    return np.minimum(d, TRUNCATION_PX).astype(np.float32)


def voxel_dedupe(pts: np.ndarray, voxel: float = VOXEL_M) -> np.ndarray:
    if pts.shape[0] == 0:
        return pts
    keys = np.floor(pts / voxel).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return pts[np.sort(idx)]


def prepare_viewpoint(capture_root: Path, name: str, cam: cio.CameraModel, nominal: Pose) -> Viewpoint:
    """Load one static viewpoint segment: median frame edges and the accumulated cloud in base_link."""
    seg = cio.load_segment(capture_root, name)
    if (cam.width, cam.height) != seg.frame_size:
        raise ValueError(f"{name}: intrinsics {cam.width}x{cam.height} but frames are {seg.frame_size}")
    n = len(seg.frame_files)
    pick = np.unique(np.linspace(0, n - 1, min(n, MEDIAN_FRAMES)).round().astype(int))
    stack = np.stack([cio.read_image(seg.frame_files[i], gray=True) for i in pick])
    gray = np.median(stack, axis=0).astype(np.uint8)
    mid = int(seg.frame_stamps[n // 2])
    base_mid = cio.odom_pose(seg, mid)
    # stillness over the frame span
    moved_m, moved_deg = 0.0, 0.0
    for s in (int(seg.frame_stamps[0]), int(seg.frame_stamps[-1])):
        p = cio.odom_pose(seg, s)
        moved_m = max(moved_m, float(np.linalg.norm(p[:3, 3] - base_mid[:3, 3])))
        moved_deg = max(moved_deg, rot_angle_deg(p[:3, :3], base_mid[:3, :3]))
    pts = cio.clouds_between(seg, int(seg.frame_stamps[0]) - 10**8, int(seg.frame_stamps[-1]) + 10**8)
    pts_base = voxel_dedupe(cio.transform_points(cio.invert_transform(base_mid), pts))
    vp = Viewpoint(name, cam, edge_distance(gray), pts_base, n, int(seg.cloud_stamps.size))
    vp.info = {"moved_m": moved_m, "moved_deg": moved_deg, "n_points": int(pts_base.shape[0])}
    if moved_m > STILL_MAX_M or moved_deg > STILL_MAX_DEG:
        vp.valid, vp.reason = False, f"robot moved {moved_m:.3f} m / {moved_deg:.2f} deg during the segment"
    else:
        nd = discontinuity_points(vp, nominal).shape[0]
        vp.info["n_disc_nominal"] = int(nd)
        if nd < MIN_DISC_POINTS:
            vp.valid, vp.reason = False, f"{nd} depth-discontinuity points at the nominal pose (< {MIN_DISC_POINTS})"
    return vp


# ---------------------------------------------------------------- E1 objective
def _to_cam(pts_base: np.ndarray, pose: Pose) -> np.ndarray:
    return (pts_base - pose.t) @ pose.R


def discontinuity_points(vp: Viewpoint, pose: Pose) -> np.ndarray:
    """Base-frame LiDAR points on the near side of a depth discontinuity in the camera's own range image.

    The range image is the one lidar_depth_node renders (same projection, splat and visibility filter).
    A visible point is a discontinuity point when, along any of +-u, +-v, the first return beyond its own
    splat (within DISC_SEARCH_PX) is more than DISC_JUMP_M farther. Comparing with the FIRST return, not
    the farthest in a window, keeps slanted surfaces (walls at grazing angles) from being flagged.
    """
    pc = _to_cam(vp.pts_base, pose)
    cam = vp.cam
    # project_points drops points; keep the index mapping by projecting with an index column trick
    z = pc[:, 2]
    keep = np.isfinite(pc).all(axis=1) & (z > cio.NODE_MIN_DEPTH_M) & (z < cio.NODE_MAX_DEPTH_M)
    idx = np.nonzero(keep)[0]
    u, v, zz = cio.project_points(pc[idx], cam, cio.NODE_MIN_DEPTH_M, cio.NODE_MAX_DEPTH_M,
                                  cio.NODE_MAX_NORMALIZED_RADIUS)
    if u.size == 0:
        return np.empty((0, 3))
    # recover which input points survived: recompute the same masks
    pz = pc[idx]
    xn, yn = pz[:, 0] / pz[:, 2], pz[:, 1] / pz[:, 2]
    r_ok = xn * xn + yn * yn <= cio.NODE_MAX_NORMALIZED_RADIUS**2
    idx = idx[r_ok]
    k1, k2, p1, p2, k3 = cam.d
    xn, yn = xn[r_ok], yn[r_ok]
    r2 = xn * xn + yn * yn
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    uu = cam.fx * (xn * radial + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)) + cam.cx
    vv = cam.fy * (yn * radial + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn) + cam.cy
    inside = (uu > -0.5) & (uu < cam.width - 0.5) & (vv > -0.5) & (vv < cam.height - 0.5)
    idx = idx[inside]
    assert idx.size == u.size
    raw = cio.render_depth_mm(u, v, zz, cam.width, cam.height, cio.NODE_SPLAT_RADIUS_PX)
    vis = cio.drop_occluded(raw, cio.NODE_OCCLUSION_WINDOW_PX, cio.NODE_OCCLUSION_MARGIN_M).astype(np.float64)
    ui, vi = np.rint(u).astype(int), np.rint(v).astype(int)
    z_mm = zz * 1000.0
    here = vis[vi, ui]
    visible = (here > 0) & (z_mm <= here + cio.NODE_OCCLUSION_MARGIN_M * 1000.0)
    # first return beyond the point's own splat along +-u and +-v, up to DISC_SEARCH_PX away
    disc = np.zeros(ui.size, bool)
    h, w = vis.shape
    for du, dv in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        first = np.zeros(ui.size)
        for k in range(cio.NODE_SPLAT_RADIUS_PX + 1, DISC_SEARCH_PX + 1):
            uu, vv = ui + du * k, vi + dv * k
            inb = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
            val = np.zeros(ui.size)
            val[inb] = vis[vv[inb], uu[inb]]
            take = (first == 0) & (val > 0)
            first[take] = val[take]
        disc |= (first > 0) & (first - z_mm > DISC_JUMP_M * 1000.0)
    disc &= visible
    return vp.pts_base[idx[disc]]


def _bilinear(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    h, w = img.shape
    u = np.clip(u, 0, w - 1.001)
    v = np.clip(v, 0, h - 1.001)
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    du, dv = u - u0, v - v0
    return (img[v0, u0] * (1 - du) * (1 - dv) + img[v0, u0 + 1] * du * (1 - dv)
            + img[v0 + 1, u0] * (1 - du) * dv + img[v0 + 1, u0 + 1] * du * dv)


def point_distances(vp: Viewpoint, pose: Pose, disc_base: np.ndarray) -> np.ndarray:
    """Truncated edge distance (px) of each discontinuity point; points leaving the image score the cap."""
    if disc_base.shape[0] == 0:
        return np.empty(0)
    pc = _to_cam(disc_base, pose)
    out = np.full(disc_base.shape[0], TRUNCATION_PX)
    z = pc[:, 2]
    ok = z > cio.NODE_MIN_DEPTH_M
    xn, yn = pc[ok, 0] / z[ok], pc[ok, 1] / z[ok]
    cam = vp.cam
    k1, k2, p1, p2, k3 = cam.d
    r2 = xn * xn + yn * yn
    radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    u = cam.fx * (xn * radial + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)) + cam.cx
    v = cam.fy * (yn * radial + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn) + cam.cy
    inside = (u > -0.5) & (u < cam.width - 0.5) & (v > -0.5) & (v < cam.height - 0.5) & (r2 <= cio.NODE_MAX_NORMALIZED_RADIUS**2)
    d = np.full(u.size, TRUNCATION_PX)
    d[inside] = _bilinear(vp.dist, u[inside], v[inside])
    out[np.nonzero(ok)[0]] = d
    return out


def vp_score(vp: Viewpoint, pose: Pose, disc_base: np.ndarray | None = None) -> float:
    """Registered E1 per-viewpoint objective: mean truncated edge distance of the discontinuity points
    extracted at ``pose`` (or of a fixed set ``disc_base``, the optimizer's inner loop)."""
    if disc_base is None:
        disc_base = discontinuity_points(vp, pose)
    d = point_distances(vp, pose, disc_base)
    return float(d.mean()) if d.size else TRUNCATION_PX


def objective(vps: list[Viewpoint], pose: Pose, weights=None) -> float:
    w = np.ones(len(vps)) if weights is None else np.asarray(weights, np.float64)
    return float(sum(wi * vp_score(vp, pose) for wi, vp in zip(w, vps) if wi > 0))


def per_vp_scores(vps: list[Viewpoint], pose: Pose) -> np.ndarray:
    return np.array([vp_score(vp, pose) for vp in vps])
