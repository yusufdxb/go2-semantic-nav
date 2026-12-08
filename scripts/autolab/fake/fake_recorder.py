#!/usr/bin/env python3
"""Fake capture_recorder.py for tests/desk rehearsal: same CLI subset and folder format, no ROS.

Data are synthesised from the fake world (FAKE_WORLD): odometry follows the world pose over the
recording, the cloud is the room walls and boxes in odom, the image is a texture whose density depends
on the heading. Ends after FAKE_REC_SECONDS (default 0.05 s; stamps cover the nominal --seconds) or
on SIGINT, like the real recorder. Refuses to overwrite an existing folder (exit 3).
"""
import argparse
import math
import os
import signal
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fakes import world, read  # noqa: E402

stop = False


def on_int(*_):
    global stop
    stop = True


def room_cloud(w):
    x0, x1, y0, y1 = w["room"]
    pts = []
    for z in np.arange(0.2, 1.2, 0.2):
        for x in np.arange(x0, x1, 0.1):
            pts += [[x, y0, z], [x, y1, z]]
        for y in np.arange(y0, y1, 0.1):
            pts += [[x0, y, z], [x1, y, z]]
        for bx, by, h in w["boxes"]:
            for t in np.arange(-h, h, 0.05):
                pts += [[bx + t, by - h, z], [bx + t, by + h, z], [bx - h, by + t, z], [bx + h, by + t, z]]
    return np.array(pts, np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--segment", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--seconds", type=float, required=True)
    ap.add_argument("--no-clouds", action="store_true")
    a, _ = ap.parse_known_args()
    signal.signal(signal.SIGINT, on_int)
    d = os.path.join(a.out, f"{a.segment}_{a.name}" if a.name else a.segment)
    if os.path.exists(d):
        print(f"refusing to overwrite {d}")
        return 3
    os.makedirs(os.path.join(d, "frames"))
    os.makedirs(os.path.join(d, "clouds"))
    print(f"[capture] {a.segment}: recording up to {a.seconds:.0f} s into {d}", flush=True)
    wp = os.environ["FAKE_WORLD"]
    p0 = read(wp)["pose"]
    t_end = time.monotonic() + float(os.environ.get("FAKE_REC_SECONDS", "0.05"))
    while not stop and (a.seconds < 100 and time.monotonic() < t_end or a.seconds >= 100):
        time.sleep(0.01)
    with world(wp) as w:
        p1 = w["pose"]
        fail = os.path.basename(d) in w["rec_fail_once"]
        if fail:
            w["rec_fail_once"].remove(os.path.basename(d))
    nominal = min(a.seconds, 4.0)
    t0 = time.time_ns()
    n_f, n_c, n_o = (0, 0, 0) if fail else (int(15 * nominal), 0 if a.no_clouds else int(10 * nominal), int(50 * nominal))
    import cv2
    rng = np.random.default_rng(int(abs(p0[2]) * 1000))
    dens = 0.15 + 0.6 * abs(math.sin(p0[2]))
    img = ((rng.random((120, 160)) < dens) * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(d, "frames", "f.jpg"), img)
    np.save(os.path.join(d, "clouds", "c.npy"), room_cloud(read(wp)))
    with open(os.path.join(d, "frames.csv"), "w") as f:
        f.write("stamp_ns,file,width,height\n")
        for i in range(n_f):
            f.write(f"{t0 + int(i * 1e9 / 15)},frames/f.jpg,160,120\n")
    with open(os.path.join(d, "clouds.csv"), "w") as f:
        f.write("stamp_ns,file,frame_id,n_points\n")
        for i in range(n_c):
            f.write(f"{t0 + int(i * 1e8)},clouds/c.npy,odom,100\n")
    with open(os.path.join(d, "odom.csv"), "w") as f:
        f.write("stamp_ns,x,y,z,qx,qy,qz,qw,wz\n")
        for i in range(n_o):
            s = i / max(1, n_o - 1)
            x = p0[0] + s * (p1[0] - p0[0])
            y = p0[1] + s * (p1[1] - p0[1])
            yaw = p0[2] + s * math.remainder(p1[2] - p0[2], 2 * math.pi)
            f.write(f"{t0 + int(i * 2e7)},{x},{y},0.3,0,0,{math.sin(yaw / 2)},{math.cos(yaw / 2)},0.0\n")
    with open(os.path.join(d, "meta.yaml"), "w") as f:
        f.write(f"segment: {a.segment}\nfake: true\n")
    return 2 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
