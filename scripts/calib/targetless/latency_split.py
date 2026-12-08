#!/usr/bin/env python3
"""C2: camera stamp lag fitted on the `fit` turns, checked on the `heldout` turns (L1, L2).

    python3 scripts/calib/targetless/latency_split.py --session DIR --intrinsics Y \
        [--prefix yaw_t] [--out results/latency/report.json]

Turn segments: one capture segment per bounded turn, capture/<prefix><i> for
i = 1..8 (default prefix `yaw_t`; a repeat sequence after an L1 failure uses
e.g. `--prefix yaw_r1_t`). Odd turns are `fit`, even turns are `heldout`.
Record each segment from about 0.5 s before the turn command to about 0.5 s
after it ends: the yaw-rate RMS gate is over every odometry sample in the set,
so slow turns or long still padding fail L1. For a 0.6 rad turn lasting T s
inside a segment of L s (smooth rate profile), RMS^2 ~ 1.5 * (0.6/T)^2 * T / L,
so RMS >= 0.2 rad/s needs roughly T * L <= 13 s^2 (e.g. T = 2 s, L = 3 s).

Per set, latency_from_capture's logic runs on the pooled turns: image yaw rate
(image_yaw_rates) and odometry yaw rate per turn, one normalized correlation per
lag over the concatenated valid samples of all turns in the set, the same
search (+-0.5 s, 5 ms, parabolic peak) and the same gates (yaw-rate RMS >= 0.2
rad/s, peak correlation >= 0.6, lag not on the search edge).
L1: gates pass on both sets. L2: |fit lag - heldout lag| <= 10 ms.
Exit 0 PASS, 2 FAIL (report written either way).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as cm  # noqa: E402
import latency_from_capture as lfc  # noqa: E402
from common import cio  # noqa: E402

MAX_LAG_S = 0.5  # latency_from_capture defaults
STEP_S = 0.005
MIN_RATE_SAMPLES = 10


def pooled_best_lag(series, max_lag=MAX_LAG_S, step=STEP_S) -> tuple[float, float]:
    """best_lag of latency_from_capture over several (t_img, r_img, t_odom, r_odom) series at once."""
    grids = []
    for t_img, r_img, t_odom, r_odom in series:
        g = np.arange(t_img[0], t_img[-1], step)
        grids.append((g, np.interp(g, t_img, r_img), t_odom, r_odom))
    lags = np.arange(-max_lag, max_lag + step / 2, step)
    corrs = np.full(lags.shape, np.nan)
    total = sum(g.size for g, *_ in grids)
    for j, lag in enumerate(lags):
        a_all, b_all = [], []
        for g, img, t_odom, r_odom in grids:
            src = g - lag
            valid = (src >= t_odom[0]) & (src <= t_odom[-1])
            a_all.append(img[valid])
            b_all.append(np.interp(src[valid], t_odom, r_odom))
        a, b = np.concatenate(a_all), np.concatenate(b_all)
        if a.size < 0.5 * total or a.std() < 1e-9 or b.std() < 1e-9:
            continue
        corrs[j] = float(np.corrcoef(a, b)[0, 1])
    if not np.isfinite(corrs).any():
        return float("nan"), float("nan")
    j = int(np.nanargmax(corrs))
    lag = float(lags[j])
    if 0 < j < len(lags) - 1 and np.isfinite(corrs[j - 1]) and np.isfinite(corrs[j + 1]):
        y0, y1, y2 = corrs[j - 1], corrs[j], corrs[j + 1]
        denom = y0 - 2 * y1 + y2
        if abs(denom) > 1e-12:
            lag += float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)) * step
    return lag, float(corrs[j])


def run_set(capture: Path, names: list[str], cam) -> dict:
    series, r_all, latency_used = [], [], []
    for name in names:
        seg = cio.load_segment(capture, name)
        c = cam or seg.camera_model()
        t_img, r_img = lfc.image_yaw_rates(seg, c)
        r_all.append(seg.odom_values[:, 7])
        latency_used.append(seg.latency_s)
        if t_img.size >= 2 and seg.odom_stamps.size >= 2:
            series.append((t_img, r_img, seg.odom_stamps / 1e9, seg.odom_values[:, 7]))
    r = np.concatenate(r_all) if r_all else np.empty(0)
    rms = float(np.sqrt(np.mean(r**2))) if r.size else 0.0
    n_samples = int(sum(s[0].size for s in series))
    out = {"turns": names, "rate_rms": rms, "n_rate_samples": n_samples,
           "latency_s_at_capture": latency_used}
    gates = {"rate_rms": rms >= lfc.MIN_RATE_RMS, "samples": n_samples >= MIN_RATE_SAMPLES}
    if series and gates["samples"]:
        lag, corr = pooled_best_lag(series)
        out.update(lag_s=lag, peak_corr=corr)
        gates["corr"] = bool(np.isfinite(corr) and corr >= lfc.MIN_CORR)
        gates["not_on_edge"] = bool(np.isfinite(lag) and abs(lag) < MAX_LAG_S - STEP_S)
    else:
        out.update(lag_s=None, peak_corr=None)
        gates["corr"] = gates["not_on_edge"] = False
    out["gates"] = {k: bool(v) for k, v in gates.items()}
    out["pass"] = all(out["gates"].values())
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", required=True)
    ap.add_argument("--intrinsics", default="")
    ap.add_argument("--prefix", default="yaw_t")
    ap.add_argument("--segments", nargs="*", default=None,
                    help="explicit turn segment names in turn order (overrides --prefix); odd = fit, even = heldout")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    session = Path(args.session)
    capture = session / "capture"
    cam = cio.load_camera_model(args.intrinsics) if args.intrinsics else None
    out = Path(args.out) if args.out else session / "results" / "latency" / "report.json"
    names = list(args.segments) if args.segments else [f"{args.prefix}{i}" for i in range(1, cm.N_LATENCY_TURNS + 1)]
    if len(names) != cm.N_LATENCY_TURNS:
        print(f"[latency_split] need {cm.N_LATENCY_TURNS} turn segments, got {len(names)}", file=sys.stderr)
        return 64
    missing = [n for n in names if not (capture / n / "meta.yaml").exists()]
    rep = {"claim": "consistency: the lag fitted on fit turns predicts the lag on held-out turns",
           "absolute_accuracy": cm.ABSOLUTE_ACCURACY, "prefix": args.prefix,
           "split": {n: ("fit" if i % 2 == 1 else "heldout") for i, n in enumerate(names, start=1)}}
    if missing:
        rep.update(status="FAIL", reasons=[f"missing turn segments {missing}"], L1=False, L2=False)
        cm.write_json(out, rep)
        print(f"[latency_split] FAIL: missing turn segments {missing}")
        return 2
    rep["fit"] = run_set(capture, names[0::2], cam)
    rep["heldout"] = run_set(capture, names[1::2], cam)
    rep["L1"] = bool(rep["fit"]["pass"] and rep["heldout"]["pass"])
    diff = (abs(rep["fit"]["lag_s"] - rep["heldout"]["lag_s"])
            if rep["fit"]["lag_s"] is not None and rep["heldout"]["lag_s"] is not None else float("nan"))
    rep["lag_diff_s"] = diff
    rep["L2"] = bool(np.isfinite(diff) and diff <= cm.L2_MAX_LAG_DIFF_S)
    reasons = []
    if not rep["L1"]:
        for k in ("fit", "heldout"):
            bad = [g for g, ok in rep[k]["gates"].items() if not ok]
            if bad:
                reasons.append(f"L1 {k} gates failed: {bad}")
    if not rep["L2"]:
        reasons.append(f"L2: |fit - heldout| lag = {diff * 1000:.1f} ms > {cm.L2_MAX_LAG_DIFF_S * 1000:.0f} ms")
    rep["status"] = "PASS" if rep["L1"] and rep["L2"] else "FAIL"
    rep["reasons"] = reasons
    if rep["fit"]["lag_s"] is not None:
        rep["recommended_latency_s"] = float(np.mean(rep["fit"]["latency_s_at_capture"])) + rep["fit"]["lag_s"]
    cm.write_json(out, rep)
    f, h = rep["fit"], rep["heldout"]
    fmt = lambda s: "n/a" if s["lag_s"] is None else f"{s['lag_s'] * 1000:+.1f} ms (corr {s['peak_corr']:.3f})"  # noqa: E731
    print(f"[latency_split] fit {fmt(f)}, heldout {fmt(h)}, L1 {rep['L1']}, L2 {rep['L2']} -> {rep['status']}")
    print(f"[latency_split] wrote {out}")
    return 0 if rep["status"] == "PASS" else 2


if __name__ == "__main__":
    sys.exit(main())
