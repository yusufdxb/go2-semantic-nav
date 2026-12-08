#!/usr/bin/env python3
"""E1 targetless camera-LiDAR extrinsics with observability and stability checks (H3),
then the held-out evaluation (H1, H2) of evaluate_heldout.py.

    python3 scripts/calib/targetless/calibrate.py --session DIR --intrinsics Y [--out DIR] [--final]

Fit data: only the viewpoints labelled `fit` in split.json (capture/<viewpoint>).
Starts: R1 rotation (rotation_from_motion on capture/move_*) with the nominal
translation, the nominal pose, and four perturbed starts (+-2 deg every axis,
+-3 cm every axis, four sign patterns). Each start: coarse rotation grid (+-3 deg,
1 deg) then alternating rounds of (re-extract discontinuities at the current pose,
6-D Nelder-Mead with that set fixed); the round pose with the lowest registered
objective is the start's result. Reported scores are always the registered
objective (discontinuities re-extracted at the scored pose).

Writes <out>/report.json (default <session>/results/calibrate/) and, only when
status is PASS, <out>/front_camera_extrinsics.yaml (nominal: false).
Exit: 0 PASS, 2 FAIL, 4 INSUFFICIENT (add viewpoints aimed at `weak_axes`).
`--final` (budget used up) turns INSUFFICIENT into FAIL, exit 2.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm  # noqa: E402
import evaluate_heldout as eh  # noqa: E402
import rotation_from_motion as r1  # noqa: E402
from common import cio  # noqa: E402
from extrinsics_from_capture import grid_refine, nelder_mead  # noqa: E402

DEG = math.radians(1.0)
NM_SCALE = np.array([0.01, 0.01, 0.01, 0.5 * DEG, 0.5 * DEG, 0.5 * DEG])
COARSE_HALF_DEG = 3.0
MAX_ROUNDS = 6
CONVERGED_DEG = 0.02
CONVERGED_M = 0.0005


def load_fit(session: Path, cam, nominal: cm.Pose) -> tuple[list[cm.Viewpoint], list[dict]]:
    split = cm.read_split(session)
    vps, skipped = [], []
    for name in cm.names_with(split, "fit"):
        try:
            vp = cm.prepare_viewpoint(session / "capture", name, cam, nominal)
        except (FileNotFoundError, ValueError) as exc:
            skipped.append({"viewpoint": name, "reason": str(exc)})
            continue
        if vp.valid:
            vps.append(vp)
        else:
            skipped.append({"viewpoint": name, "reason": vp.reason})
    return vps, skipped


def fit_from(vps, start: cm.Pose, weights=None) -> tuple[cm.Pose, float, int]:
    """Coarse rotation grid, then rounds of (fix the discontinuity set at the current pose, Nelder-Mead).

    Returns the round pose with the lowest registered objective (sets re-extracted at that pose)."""
    w = np.ones(len(vps)) if weights is None else np.asarray(weights, np.float64)
    active = [(wi, vp) for wi, vp in zip(w, vps) if wi > 0]
    centre = start
    best, best_s = start, cm.objective(vps, start, w)
    rounds = 0
    for rounds in range(1, MAX_ROUNDS + 1):
        sets = [(wi, vp, cm.discontinuity_points(vp, centre)) for wi, vp in active]

        def fixed(q, c=centre, sets=sets):
            p = c.moved(q)
            return sum(wi * cm.vp_score(vp, p, d) for wi, vp, d in sets)

        q = np.zeros(6)
        if rounds == 1:
            q = grid_refine(fixed, q, [3, 4, 5], COARSE_HALF_DEG * DEG, 1.0 * DEG)
        q = nelder_mead(fixed, q, NM_SCALE, iters=600, tol=1e-6)
        centre = centre.moved(q)
        s = cm.objective(vps, centre, w)
        if s < best_s:
            best, best_s = centre, s
        if np.all(np.abs(q[3:]) < CONVERGED_DEG * DEG) and np.all(np.abs(q[:3]) < CONVERGED_M):
            break
    return best, best_s, rounds


def contrasts(vps, p: cm.Pose) -> dict:
    """Per-axis objective rise at +-1 deg / +-2 cm vs the bootstrap SE over fit viewpoints."""
    base = cm.per_vp_scores(vps, p)
    rng = np.random.default_rng(cm.RNG_SEED + 1)
    idx = rng.integers(0, len(vps), size=(cm.CONTRAST_SE_RESAMPLES, len(vps)))
    out = {}
    for a, name in enumerate(cm.AXES):
        step = cm.OBS_CONTRAST_M if a < 3 else math.radians(cm.OBS_CONTRAST_DEG)
        q = np.zeros(6)
        q[a] = step
        up = cm.per_vp_scores(vps, p.moved(q))
        dn = cm.per_vp_scores(vps, p.moved(-q))
        c_v = 0.5 * (up + dn) - base
        total = float(c_v.sum())
        se = float(c_v[idx].sum(axis=1).std(ddof=1))
        out[name] = {"contrast_px": total, "se_px": se, "ratio": total / se if se > 0 else float("inf"),
                     "observable": bool(total > 0 and total >= cm.OBS_MIN_SE * se),
                     "per_viewpoint_px": c_v.tolist(), "step": f"{step:.4f} {'m' if a < 3 else 'rad'}"}
    return out


def hessian(vps, p: cm.Pose) -> dict:
    h = np.array([cm.OBS_CONTRAST_M] * 3 + [math.radians(cm.OBS_CONTRAST_DEG)] * 3)
    f0 = cm.objective(vps, p)

    def f(q):
        return cm.objective(vps, p.moved(q))

    hm = np.zeros((6, 6))
    for i in range(6):
        e = np.zeros(6)
        e[i] = h[i]
        hm[i, i] = f(e) + f(-e) - 2 * f0
        for j in range(i + 1, 6):
            g = np.zeros(6)
            g[j] = h[j]
            hm[i, j] = hm[j, i] = (f(e + g) - f(e - g) - f(-e + g) + f(-e - g)) / 4.0
    ev, evec = np.linalg.eigh(hm)
    return {"units": "px per (2 cm | 1 deg) step, squared", "matrix": hm.tolist(), "eigenvalues": ev.tolist(),
            "eigenvectors": evec.T.tolist(), "axes": list(cm.AXES)}


def perturbed_starts(nominal: cm.Pose) -> list[tuple[str, cm.Pose]]:
    out = []
    for k, signs in enumerate([(1, 1, 1, 1, 1, 1), (-1, -1, -1, -1, -1, -1), (1, -1, 1, -1, 1, -1),
                               (-1, 1, -1, 1, -1, 1)]):
        s = np.array(signs, np.float64)
        q = np.concatenate([s[:3] * cm.PERTURBED_START_M, s[3:] * math.radians(cm.PERTURBED_START_DEG)])
        out.append((f"perturbed_{k + 1}", nominal.moved(q)))
    return out


def _gap(a: cm.Pose, b: cm.Pose) -> tuple[float, float]:
    return cm.rot_angle_deg(a.R, b.R), float(np.linalg.norm(a.t - b.t))


def h3(results: list[dict], boot: list[dict]) -> dict:
    poses = [r["pose"] for r in results] + [b["pose"] for b in boot]
    max_r, max_t = 0.0, 0.0
    for a, b in itertools.combinations(poses, 2):
        dr, dt = _gap(a, b)
        max_r, max_t = max(max_r, dr), max(max_t, dt)
    best = min(results, key=lambda r: r["score"])
    rivals = []
    for r in results:
        dr, dt = _gap(r["pose"], best["pose"])
        if (dr > cm.H3_DISTINCT_ROT_DEG or dt > cm.H3_DISTINCT_TRANS_M) and \
                r["score"] <= best["score"] * (1 + cm.H3_AMBIGUITY_FRACTION):
            rivals.append({"start": r["start"], "score": r["score"], "rot_deg": dr, "trans_m": dt})
    stable = max_r <= cm.H3_MAX_ROT_DEG and max_t <= cm.H3_MAX_TRANS_M
    return {"pass": bool(stable and not rivals), "stable": bool(stable), "ambiguous": bool(rivals),
            "max_pairwise_rot_deg": max_r, "max_pairwise_trans_m": max_t, "distinct_rivals": rivals,
            "n_starts": len(results), "n_bootstrap_fits": len(boot)}


def weak_axes_from(obs: dict, h3rep: dict, results: list[dict]) -> list[str]:
    weak = [a for a in cm.AXES if not obs[a]["observable"]]
    if not weak and not h3rep["pass"]:
        # name the axes along which the start/bootstrap fits disagree most
        best = min(results, key=lambda r: r["score"])["pose"]
        spread = np.zeros(6)
        for r in results:
            g = cm.pose_gap(best, r["pose"])
            spread = np.maximum(spread, np.abs(np.array(g["d_xyz_cm"]) / (cm.H3_MAX_TRANS_M * 100)).tolist()
                                + np.abs(np.array(g["d_rpy_deg"]) / cm.H3_MAX_ROT_DEG).tolist())
        weak = [a for a, s in zip(cm.AXES, spread) if s > 1.0] or [cm.AXES[int(np.argmax(spread))]]
    return weak


def latency_correction(session: Path) -> float:
    p = session / "results" / "latency" / "report.json"
    if p.exists():
        rep = json.loads(p.read_text())
        if rep.get("status") == "PASS":
            return float(rep["fit"]["lag_s"])
    return 0.0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True)
    ap.add_argument("--intrinsics", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--nominal-extrinsics", default=str(cm.NOMINAL_EXTRINSICS))
    ap.add_argument("--reference-extrinsics", default=str(cm.POLE_CANDIDATE),
                    help="2026-10-19 pole candidate: reported as a reference, never ground truth")
    ap.add_argument("--final", action="store_true", help="viewpoint budget used up: INSUFFICIENT becomes FAIL")
    ap.add_argument("--skip-r1", action="store_true")
    args = ap.parse_args(argv)
    t_start = time.time()
    session = Path(args.session)
    out = Path(args.out) if args.out else session / "results" / "calibrate"
    out.mkdir(parents=True, exist_ok=True)
    yaml_path = out / "front_camera_extrinsics.yaml"
    if yaml_path.exists():
        yaml_path.unlink()  # a stale PASS file must never survive a later non-PASS run
    cam = cio.load_camera_model(args.intrinsics)
    nom_ext = cio.load_extrinsics(args.nominal_extrinsics)
    nominal = cm.Pose.from_extrinsics(nom_ext)
    rep = {"claim": "geometric consistency (fit on `fit` viewpoints, scored on `heldout`)",
           "absolute_accuracy": cm.ABSOLUTE_ACCURACY, "session": str(session),
           "nominal": nominal.as_dict()}

    # ---------------- fit phase: `fit` viewpoints and moving segments only
    vps, skipped = load_fit(session, cam, nominal)
    rep["fit_viewpoints"] = [v.name for v in vps]
    rep["skipped_fit"] = skipped
    rep["fit_viewpoint_info"] = {v.name: v.info for v in vps}
    r1rep = None
    if not args.skip_r1 and cm.moving_segments(session):
        r1rep = r1.estimate(session / "capture", cm.moving_segments(session), cam, latency_correction(session),
                            nom_ext.xyz, nom_ext.rpy)
        rep["r1"] = {k: v for k, v in r1rep.items() if k != "pairs"}
    else:
        rep["r1"] = {"status": "UNAVAILABLE", "reason": "no capture/move_* segments" if not args.skip_r1 else
                     "--skip-r1"}

    def finish(status: str, reasons: list[str], weak: list[str]) -> int:
        if status == "INSUFFICIENT" and args.final:
            status, reasons = "FAIL", reasons + ["insufficient data after the viewpoint budget (--final)"]
        rep.update(status=status, reasons=reasons, weak_axes=weak, seconds=round(time.time() - t_start, 1))
        if status == "PASS":
            data = {"nominal": False, "parent_frame": nom_ext.parent_frame, "child_frame": nom_ext.child_frame,
                    **rep["fitted"]}
            cio.extrinsics_from_dict(data)
            cio.write_yaml(yaml_path, data, header=f"Targetless E1 fit, session {session.name}. Geometric "
                                                   f"consistency on held-out viewpoints (H1-H3 PASS); absolute "
                                                   f"accuracy {cm.ABSOLUTE_ACCURACY}.")
            rep["wrote"] = str(yaml_path)
        cm.write_json(out / "report.json", rep)
        print(f"[calibrate] {status}: {'; '.join(reasons) if reasons else 'H1, H2, H3 pass'}"
              + (f"; weak axes {weak}" if weak else ""))
        print(f"[calibrate] wrote {out / 'report.json'}" + (f" and {yaml_path}" if status == "PASS" else ""))
        return {"PASS": 0, "FAIL": 2, "INSUFFICIENT": 4}[status]

    if len(vps) < 2:
        return finish("INSUFFICIENT", [f"{len(vps)} valid fit viewpoints (< 2)"], list(cm.AXES))

    starts = []
    if r1rep is not None and r1rep.get("status") == "OK":
        starts.append(("r1", cm.Pose(np.array(r1rep["R"]), nominal.t.copy())))
    starts.append(("nominal", nominal))
    starts += perturbed_starts(nominal)
    results = []
    for name, s in starts:
        p, sc, rounds = fit_from(vps, s)
        results.append({"start": name, "start_pose": s, "pose": p, "score": sc, "rounds": rounds})
        print(f"[calibrate] start {name}: score {sc:.4f} after {rounds} rounds")
    best = min(results, key=lambda r: r["score"])
    fitted = best["pose"]
    rep["fitted"] = fitted.as_dict()
    rep["fitted_score"] = best["score"]
    rep["starts"] = [{"start": r["start"], "start_pose": r["start_pose"].as_dict(), "result": r["pose"].as_dict(),
                      "score": r["score"], "rounds": r["rounds"],
                      "gap_to_best": cm.pose_gap(fitted, r["pose"])} for r in results]

    rng = np.random.default_rng(cm.RNG_SEED + 2)
    boot = []
    for k in range(cm.H3_N_BOOTSTRAP_FITS):
        w = np.bincount(rng.integers(0, len(vps), len(vps)), minlength=len(vps)).astype(float)
        p, sc, _ = fit_from(vps, best["start_pose"], w)
        boot.append({"weights": w.tolist(), "pose": p, "score": sc})
    rep["bootstrap_fits"] = [{"weights": b["weights"], "result": b["pose"].as_dict(),
                              "gap_to_best": cm.pose_gap(fitted, b["pose"])} for b in boot]
    rep["H3"] = h3(results, boot)
    obs = contrasts(vps, fitted)
    rep["observability"] = {"contrast": obs, "hessian": hessian(vps, fitted),
                            "rule": "axis unobservable if contrast (+-1 deg / +-2 cm) < 3 bootstrap SE"}
    rep["per_axis"] = {a: {"contrast_px": obs[a]["contrast_px"], "se_px": obs[a]["se_px"]} for a in cm.AXES}
    if r1rep is not None and r1rep.get("status") == "OK":
        rep["r1_vs_e1"] = {"rot_deg": cm.rot_angle_deg(np.array(r1rep["R"]), fitted.R),
                           "note": "not gating; bounds the LiDAR-to-base mount error"}
    if args.reference_extrinsics and Path(args.reference_extrinsics).exists():
        ref = cm.Pose.from_extrinsics(cio.load_extrinsics(args.reference_extrinsics))
        rep["vs_pole_candidate"] = {**cm.pose_gap(ref, fitted), "reference": args.reference_extrinsics,
                                    "label": "reference only, not ground truth (tape-measured pole positions)"}

    # ---------------- evaluation phase: `heldout` viewpoints only, after the fit is frozen
    ev = eh.run(session, cam, fitted, nominal)
    rep["heldout"] = ev
    weak = weak_axes_from(obs, rep["H3"], results)
    reasons = []
    insufficient = False
    if any(not obs[a]["observable"] for a in cm.AXES):
        insufficient = True
        reasons.append("unobservable axes " + ",".join(a for a in cm.AXES if not obs[a]["observable"]))
    if not rep["H3"]["pass"]:
        insufficient = True
        reasons.append("H3 failed (" + ("ambiguous optimum" if rep["H3"]["ambiguous"] else "unstable fits") + ")")
    if ev["status"] == "INSUFFICIENT":
        insufficient = True
        reasons.append(ev["reason"])
    if insufficient:
        return finish("INSUFFICIENT", reasons, weak)
    if ev["status"] != "PASS":
        if not ev["H1"]["pass"]:
            reasons.append(f"H1 failed (min fraction {ev['H1']['min_fraction']:.3f} < {cm.H1_PASS_FRACTION})")
        if not ev["H2"]["pass"]:
            reasons.append(f"H2 failed (median {ev['H2']['median_px']:.2f} px, ratio to nominal "
                           f"{ev['H2']['ratio_to_nominal']:.2f})")
        return finish("FAIL", reasons, [])
    return finish("PASS", [], [])


if __name__ == "__main__":
    sys.exit(main())
