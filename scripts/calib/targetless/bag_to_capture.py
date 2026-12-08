#!/usr/bin/env python3
"""Convert a ROS 2 SQLite bag (RGB + LiDAR + /tf) into one capture_io segment (development data only).

    python3 scripts/calib/targetless/bag_to_capture.py --bag X.db3 --out CAPTURE_ROOT \
        --intrinsics intr.yaml --extrinsics ext.yaml [--segment bag]

The bag is opened read-only and immutable; nothing is written next to it. Odometry
comes from /tf odom->base_link (stamped on the same clock as the images and clouds);
the yaw rate column is the finite-difference yaw rate of that pose stream.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import capture_io as cio  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "fusion"))
from extract_replay import cloud_xyz  # noqa: E402  (same PointCloud2 decoding as the replay extractor)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--segment", default="bag")
    ap.add_argument("--intrinsics", required=True)
    ap.add_argument("--extrinsics", required=True)
    ap.add_argument("--image-topic", default="/camera/front/image_raw")
    ap.add_argument("--cloud-topic", default="/go2/lidar/points")
    args = ap.parse_args(argv)

    import cv2
    from rosbags.typesys import Stores, get_typestore

    bag = Path(args.bag).resolve()
    seg = Path(args.out) / args.segment
    if bag.parent in seg.resolve().parents:
        raise SystemExit("output must not be inside the bag directory")
    (seg / "frames").mkdir(parents=True, exist_ok=True)
    (seg / "clouds").mkdir(exist_ok=True)
    store = get_typestore(Stores.ROS2_HUMBLE)
    c = sqlite3.connect(f"file:{bag}?mode=ro&immutable=1", uri=True)
    topics = {int(r[0]): (r[1], r[2]) for r in c.execute("select id,name,type from topics")}
    frames, clouds, odom = [], [], []
    for tid, _, data in c.execute("select topic_id,timestamp,data from messages order by id"):
        name, typ = topics[tid]
        if name == args.image_topic:
            m = store.deserialize_cdr(data, typ)
            ns = m.header.stamp.sec * 10**9 + m.header.stamp.nanosec
            img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)
            if m.encoding == "rgb8":
                img = img[:, :, ::-1]
            rel = f"frames/{ns}.jpg"
            cv2.imwrite(str(seg / rel), np.ascontiguousarray(img), [cv2.IMWRITE_JPEG_QUALITY, 95])
            frames.append((ns, rel, m.width, m.height))
        elif name == args.cloud_topic:
            m = store.deserialize_cdr(data, typ)
            ns = m.header.stamp.sec * 10**9 + m.header.stamp.nanosec
            xyz = cloud_xyz(m)
            xyz = xyz[np.isfinite(xyz).all(axis=1)]
            rel = f"clouds/{ns}.npy"
            np.save(seg / rel, xyz.astype(np.float32))
            clouds.append((ns, rel, m.header.frame_id, len(xyz)))
        elif name == "/tf":
            m = store.deserialize_cdr(data, typ)
            for tf in m.transforms:
                if tf.header.frame_id == "odom" and tf.child_frame_id == "base_link":
                    t, q = tf.transform.translation, tf.transform.rotation
                    ns = tf.header.stamp.sec * 10**9 + tf.header.stamp.nanosec
                    odom.append((ns, t.x, t.y, t.z, q.x, q.y, q.z, q.w))
    odom.sort()
    o = np.array(odom, dtype=np.float64)
    yaw = np.unwrap(np.arctan2(2 * (o[:, 7] * o[:, 6] + o[:, 4] * o[:, 5]), 1 - 2 * (o[:, 5] ** 2 + o[:, 6] ** 2)))
    tsec = o[:, 0] / 1e9
    wz = np.gradient(yaw, tsec) if len(o) > 2 else np.zeros(len(o))
    with open(seg / "frames.csv", "w") as f:
        f.write("stamp_ns,file,width,height\n")
        f.writelines(f"{a},{b},{w},{h}\n" for a, b, w, h in sorted(frames))
    with open(seg / "clouds.csv", "w") as f:
        f.write("stamp_ns,file,frame_id,n_points\n")
        f.writelines(f"{a},{b},{fr},{n}\n" for a, b, fr, n in sorted(clouds))
    with open(seg / "odom.csv", "w") as f:
        f.write("stamp_ns,x,y,z,qx,qy,qz,qw,wz\n")
        for row, w in zip(odom, wz):
            f.write(",".join(str(v) for v in row) + f",{w}\n")
    with open(args.intrinsics) as f:
        intr = yaml.safe_load(f)
    with open(args.extrinsics) as f:
        ext = yaml.safe_load(f)
    cio.write_yaml(seg / "meta.yaml", {"segment": args.segment, "camera_frame": "front_camera_optical_frame",
                                       "latency_s": 0.0, "fixed_frame": "odom", "intrinsics": intr,
                                       "extrinsics": ext, "notes": f"converted from {bag.name} (development data)"})
    print(f"[bag_to_capture] {len(frames)} frames, {len(clouds)} clouds, {len(odom)} odom poses -> {seg}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
