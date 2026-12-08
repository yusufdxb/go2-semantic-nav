"""Recorder integration: one capture_recorder.py process per segment, plus data validity checks.

Segment folder names come from capture_recorder's own rule (`<segment>_<name>`):
  survey heading k   scene --name survey_H<k>   -> scene_survey_H3
  viewpoint          scene --name V07           -> scene_V07        (static, 4 s)
  moving (to V07)    scene --name move_V07      -> scene_move_V07   (R1 only, never held-out scoring)
  latency turn       yaw   --name T03           -> yaw_T03          (planner.LATENCY_SEGMENT_FMT)
"""

from __future__ import annotations

import csv
import math
import os
import signal
import subprocess
import time

import numpy as np

# Validity thresholds (static 4 s segment; the GO2 front camera runs ~15 fps, the relayed cloud ~10-15 Hz,
# odometry ~150 Hz but the relay may cap it). Generous minimums: they catch a dead stream, not a slow one.
MIN_FRAMES = {"static": 20, "moving": 10, "yaw": 10}
MIN_CLOUDS = {"static": 20, "moving": 5, "yaw": 0}
MIN_ODOM = {"static": 40, "moving": 20, "yaw": 40}
MAX_STAMP_OFFSET_S = 0.5      # median frame stamp vs median cloud stamp, and frames inside the odom span
MIN_SHARPNESS = 20.0          # variance of the Laplacian on the median-time frame (static only)


def folder(segment: str, name: str) -> str:
    return f"{segment}_{name}" if name else segment


class Recording:
    """A running capture_recorder process (one segment)."""

    def __init__(self, proc: subprocess.Popen, seg_dir: str, log_path: str):
        self.proc, self.dir, self.log = proc, seg_dir, log_path

    def stop(self, timeout: float = 20.0) -> int:
        """SIGINT: the recorder treats it as the end of the segment and writes meta.yaml."""
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)
        try:
            return self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            return self.proc.wait()

    def poll(self):
        return self.proc.poll()


def set_aside(seg_dir: str) -> str | None:
    """A segment left by a crashed or invalid attempt is renamed, never deleted or overwritten."""
    if not os.path.exists(seg_dir):
        return None
    n = 1
    while os.path.exists(f"{seg_dir}.attempt{n}"):
        n += 1
    os.rename(seg_dir, f"{seg_dir}.attempt{n}")
    return f"{seg_dir}.attempt{n}"


def start(cmd_prefix: list[str], capture_dir: str, segment: str, name: str, seconds: float,
          extra: list[str], log_dir: str, env: dict | None = None) -> Recording:
    os.makedirs(log_dir, exist_ok=True)
    seg_dir = os.path.join(capture_dir, folder(segment, name))
    log_path = os.path.join(log_dir, f"rec_{folder(segment, name)}.log")
    cmd = list(cmd_prefix) + ["--out", capture_dir, "--segment", segment, "--name", name,
                              "--seconds", f"{seconds:g}"] + list(extra)
    logf = open(log_path, "ab")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            env=env, start_new_session=True)
    logf.close()
    return Recording(proc, seg_dir, log_path)


def _read_csv(path: str) -> list[list[str]]:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [r for r in csv.reader(f) if r and not r[0].startswith("#") and r[0].strip().lstrip("-").isdigit()]


def sharpness(path: str) -> float | None:
    try:
        import cv2
    except ImportError:
        return None
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return float(cv2.Laplacian(img, cv2.CV_64F).var())


def validate(seg_dir: str, kind: str) -> dict:
    """kind: static | moving | yaw. Returns {"ok", "reasons", "stats"}; never raises on bad data."""
    reasons: list[str] = []
    frames = _read_csv(os.path.join(seg_dir, "frames.csv"))
    clouds = _read_csv(os.path.join(seg_dir, "clouds.csv"))
    odom = _read_csv(os.path.join(seg_dir, "odom.csv"))
    stats = {"frames": len(frames), "clouds": len(clouds), "odom": len(odom),
             "meta": os.path.exists(os.path.join(seg_dir, "meta.yaml"))}
    if not stats["meta"]:
        reasons.append("no meta.yaml (recorder did not finish)")
    if len(frames) < MIN_FRAMES[kind]:
        reasons.append(f"frames {len(frames)} < {MIN_FRAMES[kind]}")
    if len(clouds) < MIN_CLOUDS[kind]:
        reasons.append(f"clouds {len(clouds)} < {MIN_CLOUDS[kind]}")
    if len(odom) < MIN_ODOM[kind]:
        reasons.append(f"odom {len(odom)} < {MIN_ODOM[kind]}")
    if frames and odom:
        fs = np.array([int(r[0]) for r in frames], np.int64)
        os_ = np.array([int(r[0]) for r in odom], np.int64)
        lo, hi = os_.min() - MAX_STAMP_OFFSET_S * 1e9, os_.max() + MAX_STAMP_OFFSET_S * 1e9
        inside = float(np.mean((fs >= lo) & (fs <= hi)))
        stats["frames_in_odom_span"] = round(inside, 3)
        if inside < 0.9:
            reasons.append(f"only {inside:.0%} of frame stamps inside the odometry span (clock/stamp sync)")
        if clouds:
            cs = np.array([int(r[0]) for r in clouds], np.int64)
            off = abs(float(np.median(fs) - np.median(cs))) / 1e9
            stats["frame_cloud_offset_s"] = round(off, 3)
            if off > MAX_STAMP_OFFSET_S:
                reasons.append(f"frame vs cloud median stamp offset {off:.2f} s > {MAX_STAMP_OFFSET_S}")
    if kind == "static" and frames:
        mid = frames[len(frames) // 2]
        sh = sharpness(os.path.join(seg_dir, mid[1]))
        stats["sharpness"] = None if sh is None else round(sh, 1)
        if sh is not None and sh < MIN_SHARPNESS:
            reasons.append(f"blurred: Laplacian variance {sh:.1f} < {MIN_SHARPNESS}")
    if kind == "static" and odom:
        xs = np.array([[float(r[1]), float(r[2])] for r in odom])
        q = np.array([[float(r[6]), float(r[7])] for r in odom])
        yaw = 2 * np.arctan2(q[:, 0], q[:, 1])
        moved = float(np.linalg.norm(xs.max(0) - xs.min(0)))
        turned = float(np.ptp(np.unwrap(yaw)))
        stats["moved_m"], stats["turned_rad"] = round(moved, 4), round(turned, 4)
        if moved > 0.05 or turned > math.radians(3):
            reasons.append(f"robot not still: moved {moved:.3f} m, turned {turned:.3f} rad")
    return {"ok": not reasons, "reasons": reasons, "stats": stats}


def load_static(seg_dir: str):
    """(median-time grayscale frame or None, Nx3 cloud points in the clouds' frame) for survey scoring."""
    frames = _read_csv(os.path.join(seg_dir, "frames.csv"))
    gray = None
    if frames:
        try:
            import cv2
            gray = cv2.imread(os.path.join(seg_dir, frames[len(frames) // 2][1]), cv2.IMREAD_GRAYSCALE)
        except ImportError:
            gray = None
    pts = []
    for r in _read_csv(os.path.join(seg_dir, "clouds.csv")):
        p = os.path.join(seg_dir, r[1])
        if os.path.exists(p):
            pts.append(np.load(p))
    cloud = np.concatenate(pts) if pts else np.zeros((0, 3), np.float32)
    return gray, cloud


READY_MARK = b"recording up to"   # capture_recorder.py prints it once subscribed (after rclpy init)


def wait_ready(rec: Recording, timeout: float, tick) -> bool:
    """True once the recorder announced it is recording; a moving segment's motion starts only then
    (a SIGINT before rclpy init would kill the recorder without meta.yaml)."""
    t_end = time.monotonic() + timeout
    while time.monotonic() < t_end:
        try:
            with open(rec.log, "rb") as f:
                if READY_MARK in f.read():
                    return True
        except OSError:
            pass
        if rec.poll() is not None:
            return False
        tick(0.02)
    return False


def wait(rec: Recording, timeout: float, tick) -> int | None:
    """Wait for a recorder to end by itself, calling tick() so the heartbeat stays alive."""
    t_end = time.monotonic() + timeout
    while time.monotonic() < t_end:
        rc = rec.poll()
        if rc is not None:
            return rc
        tick(0.1)
    return None
