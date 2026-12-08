#!/usr/bin/env python3
"""Assemble a development session (split.json + capture/) from existing captures, for tool development only.

    python3 scripts/calib/targetless/make_dev_session.py --out DIR \
        --cut SRC_CAPTURE_ROOT/SEGMENT:NAME:T0:T1 ...   (seconds from the segment's first odom sample)
        --link SRC_SEGMENT_DIR:NAME ...

Cut segments reuse the source frames/ and clouds/ through symlinks and filter the CSVs to [T0, T1]
(odometry padded by 0.5 s). Static viewpoints are labelled by the registered rule in the order given
(every third, starting with the second, is heldout); names starting with move_ or yaw_ are not
viewpoints. Nothing is written to the sources. Sessions built this way are NOT evidence: the
autonomous runner, not this script, produces evaluation sessions.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from pathlib import Path


def _filter(src: Path, dst: Path, lo: int, hi: int) -> int:
    with open(src, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        dst.write_text(src.read_text())
        return 0
    keep = [r for r in rows if lo <= int(r["stamp_ns"]) <= hi]
    with open(dst, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(keep)
    return len(keep)


def cut(src_seg: Path, out: Path, t0: float, t1: float) -> None:
    with open(src_seg / "odom.csv") as f:
        first = int(next(csv.DictReader(f))["stamp_ns"])
    lo, hi = first + int(t0 * 1e9), first + int(t1 * 1e9)
    out.mkdir(parents=True)
    shutil.copy(src_seg / "meta.yaml", out / "meta.yaml")
    for d in ("frames", "clouds"):
        os.symlink((src_seg / d).resolve(), out / d)
    n = _filter(src_seg / "frames.csv", out / "frames.csv", lo, hi)
    _filter(src_seg / "clouds.csv", out / "clouds.csv", lo, hi)
    _filter(src_seg / "odom.csv", out / "odom.csv", lo - 500_000_000, hi + 500_000_000)
    print(f"[dev_session] {out.name}: {n} frames from {src_seg} [{t0}, {t1}] s")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cut", action="append", default=[])
    ap.add_argument("--link", action="append", default=[])
    args = ap.parse_args(argv)
    out = Path(args.out)
    cap = out / "capture"
    cap.mkdir(parents=True, exist_ok=False)
    order = []
    for spec in args.cut:
        src, name, t0, t1 = spec.rsplit(":", 3)
        cut(Path(src), cap / name, float(t0), float(t1))
        order.append(name)
    for spec in args.link:
        src, name = spec.rsplit(":", 1)
        os.symlink(Path(src).resolve(), cap / name)
        order.append(name)
    views = [n for n in order if not n.startswith(("move_", "yaw_"))]
    split = {n: ("heldout" if i % 3 == 1 else "fit") for i, n in enumerate(views)}
    (out / "split.json").write_text(json.dumps(split, indent=1))
    print(f"[dev_session] {len(views)} viewpoints ({sum(v == 'heldout' for v in split.values())} heldout) -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
