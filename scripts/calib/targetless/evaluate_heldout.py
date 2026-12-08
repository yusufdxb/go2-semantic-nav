#!/usr/bin/env python3
"""H1 (discrimination) and H2 (held-out alignment) on the session's `heldout` viewpoints only.

    python3 scripts/calib/targetless/evaluate_heldout.py --session DIR --intrinsics Y \
        --extrinsics fitted.yaml [--nominal-extrinsics N.yaml] [--out results/evaluate/report.json]

H1: per held-out viewpoint, the E1 score (mean truncated edge distance, discontinuities
re-extracted at each pose) of the fitted pose and of 12 perturbed poses (+-1 deg about
base x/y/z, +-3 cm along base x/y/z). Paired bootstrap over viewpoints, 2000 resamples,
numpy.random.default_rng(20261207): for each perturbation, the fraction of resamples in
which the summed perturbed score exceeds the summed fitted score. PASS if every fraction
is >= 0.95.

H2: the median of the truncated edge distances of all held-out discontinuity points
(pooled over held-out viewpoints) at the fitted pose is <= 3.0 px and <= 0.5x the same
statistic at the nominal pose.

Exit: 0 both pass, 2 either fails, 4 fewer than 3 valid held-out viewpoints.
Only names labelled `heldout` in split.json are ever loaded here.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm  # noqa: E402
from common import cio  # noqa: E402


def load_heldout(session: Path, cam, nominal: cm.Pose) -> tuple[list[cm.Viewpoint], list[dict]]:
    split = cm.read_split(session)
    vps, skipped = [], []
    for name in cm.names_with(split, "heldout"):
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


def h1(vps: list[cm.Viewpoint], fitted: cm.Pose) -> dict:
    base = cm.per_vp_scores(vps, fitted)
    perts, diffs = [], []
    for axis in range(6):
        for sign in (+1.0, -1.0):
            s = cm.per_vp_scores(vps, fitted.moved(cm.unit_perturbation(axis, sign)))
            perts.append(f"{'+' if sign > 0 else '-'}{cm.AXES[axis]}")
            diffs.append(s - base)
    d = np.array(diffs)  # (12, n_vp)
    assert d.shape[0] == cm.H1_N_PERTURBATIONS
    rng = np.random.default_rng(cm.RNG_SEED)
    idx = rng.integers(0, len(vps), size=(cm.H1_RESAMPLES, len(vps)))
    sums = d[:, idx].sum(axis=2)  # (12, resamples)
    frac = (sums > 0).mean(axis=1)
    return {"pass": bool(frac.min() >= cm.H1_PASS_FRACTION), "min_fraction": float(frac.min()),
            "fraction": dict(zip(perts, frac.tolist())),
            "mean_score_rise_px": dict(zip(perts, d.mean(axis=1).tolist())),
            "fitted_score_px": dict(zip([v.name for v in vps], base.tolist())),
            "resamples": cm.H1_RESAMPLES, "seed": cm.RNG_SEED}


def pooled_median(vps: list[cm.Viewpoint], pose: cm.Pose) -> tuple[float, dict]:
    per, allpts = {}, []
    for vp in vps:
        d = cm.point_distances(vp, pose, cm.discontinuity_points(vp, pose))
        per[vp.name] = float(np.median(d)) if d.size else cm.TRUNCATION_PX
        allpts.append(d)
    allpts = np.concatenate(allpts) if allpts else np.empty(0)
    return (float(np.median(allpts)) if allpts.size else cm.TRUNCATION_PX), per


def h2(vps: list[cm.Viewpoint], fitted: cm.Pose, nominal: cm.Pose) -> dict:
    m_fit, per_fit = pooled_median(vps, fitted)
    m_nom, per_nom = pooled_median(vps, nominal)
    ratio = m_fit / m_nom if m_nom > 0 else float("inf")
    return {"pass": bool(m_fit <= cm.H2_MAX_MEDIAN_PX and ratio <= cm.H2_MAX_RATIO_TO_NOMINAL),
            "median_px": m_fit, "nominal_median_px": m_nom, "ratio_to_nominal": ratio,
            "per_viewpoint_median_px": per_fit, "nominal_per_viewpoint_median_px": per_nom,
            "statistic": "median over all held-out discontinuity points (pooled), truncated at 20 px"}


def run(session: Path, cam, fitted: cm.Pose, nominal: cm.Pose) -> dict:
    vps, skipped = load_heldout(session, cam, nominal)
    rep = {"heldout_viewpoints": [v.name for v in vps], "skipped_heldout": skipped,
           "claim": "geometric consistency on held-out viewpoints", "absolute_accuracy": cm.ABSOLUTE_ACCURACY}
    if len(vps) < cm.MIN_HELDOUT_VIEWPOINTS:
        rep.update(status="INSUFFICIENT", reason=f"{len(vps)} valid held-out viewpoints "
                                                 f"(< {cm.MIN_HELDOUT_VIEWPOINTS})")
        return rep
    rep["H1"] = h1(vps, fitted)
    rep["H2"] = h2(vps, fitted, nominal)
    rep["status"] = "PASS" if rep["H1"]["pass"] and rep["H2"]["pass"] else "FAIL"
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True)
    ap.add_argument("--intrinsics", required=True)
    ap.add_argument("--extrinsics", required=True)
    ap.add_argument("--nominal-extrinsics", default=str(cm.NOMINAL_EXTRINSICS))
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    session = Path(args.session)
    cam = cio.load_camera_model(args.intrinsics)
    fitted = cm.Pose.from_extrinsics(cio.load_extrinsics(args.extrinsics))
    nominal = cm.Pose.from_extrinsics(cio.load_extrinsics(args.nominal_extrinsics))
    rep = run(session, cam, fitted, nominal)
    out = Path(args.out) if args.out else session / "results" / "evaluate" / "report.json"
    cm.write_json(out, rep)
    if "H1" in rep:
        print(f"[heldout] H1 min fraction {rep['H1']['min_fraction']:.3f} ({'pass' if rep['H1']['pass'] else 'FAIL'}), "
              f"H2 median {rep['H2']['median_px']:.2f} px vs nominal {rep['H2']['nominal_median_px']:.2f} px "
              f"({'pass' if rep['H2']['pass'] else 'FAIL'})")
    print(f"[heldout] {rep['status']}; wrote {out}")
    return {"PASS": 0, "FAIL": 2}.get(rep["status"], 4)


if __name__ == "__main__":
    sys.exit(main())
