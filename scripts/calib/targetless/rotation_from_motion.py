#!/usr/bin/env python3
"""R1: camera rotation in base_link from motion, independent of the LiDAR.

    python3 scripts/calib/targetless/rotation_from_motion.py --session DIR --intrinsics Y \
        [--segments move_a,move_b] [--latency-s 0.0] [--out results/r1/report.json]

For frame pairs inside moving segments (capture/move_*), the camera's relative
rotation comes from the essential matrix (SIFT matches, RANSAC, recoverPose) and
the base's relative rotation from odometry. Turn pairs give rotation axes
(base axis = X * camera axis), forward-walk pairs give translation directions
(base direction = X * camera direction). X, the camera rotation in base_link, is
the Wahba solution (SVD) over all pairs, every pair weighted 1. Turn pairs use the full
essential matrix; walk pairs (base rotation <= 2 deg) take the camera rotation
from odometry through the nominal rotation (second order in its error) and fit
only the translation direction (coplanarity, 2-point RANSAC), which is far
better conditioned than a 5-point essential matrix at small parallax.

Observability: the Wahba information matrix H = sum w (I - a a^T) over the base
vectors a. A rotation about base axis k is pinned only by vectors not parallel
to k: turns about the vertical pin roll and pitch, forward walks pin pitch and
yaw. An axis whose information is below R1_MIN_AXIS_INFO_FRACTION of the
largest is reported unobservable. R1 never uses static viewpoints and is never
used for held-out scoring.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm  # noqa: E402
from common import cio  # noqa: E402

TURN_MIN_DEG = 4.0  # pair rotation window for axis pairs
TURN_MAX_DEG = 20.0
WALK_MIN_M = 0.3  # pair translation for direction pairs
WALK_MAX_ROT_DEG = 2.0
MIN_INLIERS = 30
ANGLE_AGREE_DEG = 1.0  # |camera rotation angle - base rotation angle|: rejects bad pairs / bad sync
R1_MIN_AXIS_INFO_FRACTION = 0.1
R1_MIN_PAIRS = 4
R1_MAX_RESIDUAL_DEG = 2.0  # median angle between a base vector and X * camera vector
RANSAC_PX = 1.0


def _match(img1, img2, sift, cam):
    import cv2

    k1, d1 = sift.detectAndCompute(img1, None)
    k2, d2 = sift.detectAndCompute(img2, None)
    if d1 is None or d2 is None or len(k1) < MIN_INLIERS or len(k2) < MIN_INLIERS:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < 0.75 * n.distance]
    if len(good) < MIN_INLIERS:
        return None
    p1 = np.float64([k1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    p2 = np.float64([k2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    n1 = cv2.undistortPoints(p1, cam.k, cam.d).reshape(-1, 2)
    n2 = cv2.undistortPoints(p2, cam.k, cam.d).reshape(-1, 2)
    return n1, n2


def _relative_camera(n1, n2, fx):
    """Pose of camera 2 in camera 1: (rotation, unit translation direction, inliers)."""
    import cv2

    e, mask = cv2.findEssentialMat(n1, n2, focal=1.0, pp=(0.0, 0.0), method=cv2.RANSAC, prob=0.999,
                                   threshold=RANSAC_PX / fx)
    if e is None or e.shape != (3, 3):
        return None
    n_in, r, t, mask2 = cv2.recoverPose(e, n1, n2, focal=1.0, pp=(0.0, 0.0), mask=mask)
    if n_in < MIN_INLIERS:
        return None
    r_c = r.T  # recoverPose: x2 = R x1 + t
    t_c = (-r.T @ t).ravel()
    return r_c, t_c / max(np.linalg.norm(t_c), 1e-12), int(n_in)


def _translation_direction(n1, n2, r_c, fx, rng):
    """Direction of camera 2's centre in camera 1 for a near-pure translation with known rotation r_c.

    Coplanarity: c . (x1 x r_c x2) = 0 for every match; 2-point RANSAC, SVD refit, sign by positive depths.
    """
    x1 = np.column_stack([n1, np.ones(len(n1))])
    w2 = np.column_stack([n2, np.ones(len(n2))]) @ r_c.T
    m = np.cross(x1, w2)
    norm = np.linalg.norm(m, axis=1)
    ok = norm > 1e-9
    x1, w2, m = x1[ok], w2[ok], m[ok] / norm[ok, None]
    if len(m) < MIN_INLIERS:
        return None
    thr = RANSAC_PX / fx
    best = None
    for _ in range(300):
        i, j = rng.choice(len(m), 2, replace=False)
        c = np.cross(m[i], m[j])
        if np.linalg.norm(c) < 1e-6:
            continue
        c /= np.linalg.norm(c)
        inl = np.abs(m @ c) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < MIN_INLIERS:
        return None
    c = np.linalg.svd(m[best])[2][-1]
    pos = 0
    for a, b in zip(x1[best], w2[best]):
        z = np.linalg.lstsq(np.column_stack([a, -b]), c, rcond=None)[0]
        pos += 1 if (z > 0).all() else (-1 if (z < 0).all() else 0)
    return (c if pos >= 0 else -c), int(best.sum())


def _rotvec(r):
    import cv2

    return cv2.Rodrigues(np.ascontiguousarray(r))[0].ravel()


def collect_pairs(seg, cam, latency_s: float, t_nominal: np.ndarray, r_nominal: np.ndarray) -> list[dict]:
    import cv2

    rng = np.random.default_rng(cm.RNG_SEED)
    sift = cv2.SIFT_create(nfeatures=3000)
    stamps = seg.frame_stamps - int(latency_s * 1e9)
    poses = []
    for s in stamps:
        try:
            poses.append(cio.odom_pose(seg, int(s)))
        except ValueError:
            poses.append(None)
    pairs = []
    i, n = 0, len(stamps)
    cache = {}

    def gray(k):
        if k not in cache:
            cache.clear()
            cache[k] = cio.read_image(seg.frame_files[k], gray=True)
        return cache[k]

    while i < n - 1:
        if poses[i] is None:
            i += 1
            continue
        chosen = None
        for j in range(i + 1, n):
            if poses[j] is None:
                continue
            a = cio.invert_transform(poses[i]) @ poses[j]
            ang = cm.rot_angle_deg(np.eye(3), a[:3, :3])
            dist = float(np.linalg.norm(a[:3, 3]))
            if ang > TURN_MAX_DEG:
                break
            if ang >= TURN_MIN_DEG:
                chosen = (j, "turn", a)
                break
            if dist >= WALK_MIN_M and ang <= WALK_MAX_ROT_DEG:
                chosen = (j, "walk", a)
                break
            if ang > WALK_MAX_ROT_DEG and dist >= 0.5 * WALK_MIN_M:
                break  # a turning walk: neither a clean turn pair nor a clean walk pair yet
        if chosen is None:
            i += 1
            continue
        j, kind, a = chosen
        img_i = cio.read_image(seg.frame_files[i], gray=True)
        m = _match(img_i, gray(j), sift, cam)
        rel = None
        if m is not None and kind == "turn":
            rel = _relative_camera(*m, cam.fx)
        elif m is not None:
            r_c = r_nominal.T @ a[:3, :3] @ r_nominal  # second-order in the nominal rotation error
            td = _translation_direction(*m, r_c, cam.fx, rng)
            rel = (r_c, td[0], td[1]) if td is not None else None
        if rel is not None:
            r_c, t_c, n_in = rel
            rec = {"segment": seg.path.name, "i": i, "j": j, "kind": kind, "inliers": n_in,
                   "base_angle_deg": cm.rot_angle_deg(np.eye(3), a[:3, :3]),
                   "cam_angle_deg": cm.rot_angle_deg(np.eye(3), r_c)}
            if kind == "turn":
                rb, rc = _rotvec(a[:3, :3]), _rotvec(r_c)
                rec.update(a=rb / np.linalg.norm(rb), b=rc / np.linalg.norm(rc), w=1.0)
            else:
                ta = a[:3, 3] + (a[:3, :3] - np.eye(3)) @ t_nominal  # base translation seen by the camera centre
                rec.update(a=ta / np.linalg.norm(ta), b=t_c, w=1.0)
            rec["ok"] = kind == "walk" or abs(rec["cam_angle_deg"] - rec["base_angle_deg"]) <= ANGLE_AGREE_DEG
            pairs.append(rec)
        i = j
    return pairs


def wahba(a: np.ndarray, b: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """X minimizing sum w |a - X b|^2; returns (X, singular values of the attitude profile matrix)."""
    bm = (w[:, None, None] * a[:, :, None] * b[:, None, :]).sum(axis=0)
    u, s, vt = np.linalg.svd(bm)
    d = np.diag([1.0, 1.0, np.linalg.det(u) * np.linalg.det(vt)])
    return u @ d @ vt, s


def estimate(capture_root: Path, segments: list[str], cam, latency_s: float = 0.0,
             t_nominal=(0.32, 0.0, 0.03), rpy_nominal=(-math.pi / 2, 0.0, -math.pi / 2)) -> dict:
    pairs = []
    for name in segments:
        seg = cio.load_segment(capture_root, name)
        pairs += collect_pairs(seg, cam, latency_s, np.asarray(t_nominal, np.float64), cio.rpy_to_matrix(*rpy_nominal))
    used = [p for p in pairs if p["ok"]]
    out = {"segments": segments, "latency_s": latency_s, "n_pairs": len(pairs), "n_used": len(used),
           "n_turn": sum(p["kind"] == "turn" for p in used), "n_walk": sum(p["kind"] == "walk" for p in used),
           "n_rejected_angle": len(pairs) - len(used)}
    if len(used) < R1_MIN_PAIRS:
        out.update(status="INSUFFICIENT", reason=f"{len(used)} usable motion pairs (< {R1_MIN_PAIRS})",
                   observable_axes=[],
                   weak_axes=["roll", "pitch", "yaw"])
        return out
    a = np.array([p["a"] for p in used])
    b = np.array([p["b"] for p in used])
    w = np.array([p["w"] for p in used])
    x, s = wahba(a, b, w)
    info = (w[:, None, None] * (np.eye(3)[None] - a[:, :, None] * a[:, None, :])).sum(axis=0)
    diag = np.diag(info)
    frac = diag / max(diag.max(), 1e-12)
    names = ("roll", "pitch", "yaw")
    weak = [n for n, f in zip(names, frac) if f < R1_MIN_AXIS_INFO_FRACTION]
    resid = [math.degrees(math.acos(np.clip(float(ai @ (x @ bi)), -1, 1))) for ai, bi in zip(a, b)]
    consistent = float(np.median(resid)) <= R1_MAX_RESIDUAL_DEG
    out.update(
        status="OK" if not weak and consistent else "INSUFFICIENT",
        reason="" if consistent else f"pairs disagree: median residual {np.median(resid):.2f} deg "
                                     f"> {R1_MAX_RESIDUAL_DEG}",
        R=x.tolist(), rpy=list(cio.matrix_to_rpy(x)),
        singular_values=s.tolist(),
        axis_information=dict(zip(names, diag.tolist())),
        axis_information_fraction=dict(zip(names, frac.tolist())),
        observable_axes=[n for n in names if n not in weak], weak_axes=weak,
        residual_deg_median=float(np.median(resid)), residual_deg_max=float(np.max(resid)),
        pairs=[{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in p.items()} for p in pairs],
    )
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True)
    ap.add_argument("--intrinsics", required=True)
    ap.add_argument("--segments", default="", help="comma list (default: every capture/move_* segment)")
    ap.add_argument("--latency-s", type=float, default=0.0, help="extra image-stamp lag to remove (s)")
    ap.add_argument("--nominal-extrinsics", default=str(cm.NOMINAL_EXTRINSICS))
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    session = Path(args.session)
    segs = args.segments.split(",") if args.segments else cm.moving_segments(session)
    cam = cio.load_camera_model(args.intrinsics)
    nominal = cio.load_extrinsics(args.nominal_extrinsics)
    rep = estimate(session / "capture", segs, cam, args.latency_s, nominal.xyz, nominal.rpy)
    out = Path(args.out) if args.out else session / "results" / "r1" / "report.json"
    cm.write_json(out, rep)
    if "rpy" in rep and rep["status"] == "OK":
        print(f"[r1] {rep['n_used']} pairs ({rep['n_turn']} turn, {rep['n_walk']} walk), rpy deg "
              f"{np.round(np.degrees(rep['rpy']), 3).tolist()}, weak {rep['weak_axes']}, "
              f"residual median {rep['residual_deg_median']:.3f} deg")
    else:
        print(f"[r1] {rep['status']}: {rep['reason'] or 'weak axes ' + str(rep['weak_axes'])}")
    print(f"[r1] wrote {out}")
    return 0 if rep["status"] == "OK" else 4


if __name__ == "__main__":
    sys.exit(main())
