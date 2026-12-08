"""Pure planning functions for the autonomous lab session (docs/autonomous_lab.md).

Nothing here talks to ROS, files or the robot. Every function takes plain
numbers / numpy arrays and returns plain data, so the rules that decide where
the robot goes and which data is held out are unit tested in isolation.

Frames: all poses are (x, y, yaw) in the session's *origin frame*: the base
pose at session start (geofence origin). The runner converts to and from odom.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

# ---- registered constants (docs/preregistration/targetless-calibration.md); tests pin them ----
N_HEADINGS = 8                 # survey: 8 headings x 4 s static segments
STATIC_SECONDS = 4.0           # every static segment (survey heading or viewpoint)
LATENCY_TURNS = 8              # one latency sequence
LATENCY_TURN_RAD = 0.6         # +-0.6 rad, alternating, starting positive
LATENCY_EXTRA_SEQUENCES = 2    # L1 failure allows up to 2 more sequences
MIN_HELDOUT = 3                # at least 3 heldout viewpoints
INITIAL_VIEWPOINTS = 36        # first round: 24 fit + 12 heldout. Not fixed by the pre-registration; set
                               # 2026-12-07 before any session data because synthetic H3 needed ~25-35 fit views
                               # (docs/dev_notes_targetless.md); 9 would exhaust the re-plan budget on H3 alone.
MAX_REPLAN_ROUNDS = 3          # insufficient data: up to 3 more rounds
MAX_VIEWS_PER_ROUND = 6        # each adds at most 6 viewpoints
# Latency segment naming (assumed contract with scripts/calib/targetless/latency_split.py):
# one capture_recorder segment `yaw` with --name T01 -> folder yaw_T01. Keep it one constant.
LATENCY_SEGMENT_FMT = "yaw_T{:02d}"

# ---- motion limits mirrored from the primitive_server contract (enforced again there) ----
TURN_MAX_RAD = math.pi / 2
WALK_MIN_M = 0.10
WALK_MAX_M = 1.0
# Arrival tolerance for a viewpoint position. The qualified walk overshoots short requests (live session
# 20261208T013058Z: 0.10 m asked -> 0.18 m walked, 0.16 -> 0.26), so a tighter tolerance chases the target
# with tiny walks and never arrives. The viewpoint's real pose is recorded, so exactness is not needed.
ARRIVE_M = 0.30
GEOFENCE_M = 2.5
GEOFENCE_MARGIN_M = 0.5        # plan inside geofence - margin so odometry error never hits the fence
CLEARANCE_M = 0.9              # free space kept around the planned path and viewpoint (0.6 walked into hidden gaps live)
MIN_VIEW_DIST_M = 0.6          # camera never planned closer than this to the target surface

WEAK_AXES = ("x", "y", "z", "roll", "pitch", "yaw")


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def q4(x: float) -> float:
    """Round toward zero to 4 decimals: a rounded request never exceeds the limit it was planned under."""
    return math.trunc(x * 1e4) / 1e4


# ------------------------------------------------------------------ split rule

def split_label(index_1based: int) -> str:
    """Registered rule: ordered by planning time, every third viewpoint is heldout, starting with the second."""
    if index_1based < 1:
        raise ValueError("viewpoint index is 1-based")
    return "heldout" if index_1based % 3 == 2 else "fit"


def latency_turn_sequence(seq: int = 0, n: int = LATENCY_TURNS, rad: float = LATENCY_TURN_RAD) -> list[dict]:
    """Sequence `seq` (0 = first, 1..2 = L1 retries): n turns, +-rad alternating starting +.

    Odd turns (1-based within the sequence) are fit, even ones heldout. Numbering
    continues across sequences (T09.. for the second) so no segment is ever overwritten.
    The pre-turn yaw (relative to the sequence start yaw) makes every turn repeatable on resume.
    """
    out = []
    for k in range(1, n + 1):
        sign = 1.0 if k % 2 == 1 else -1.0
        idx = seq * n + k
        out.append({"id": f"T{idx:02d}", "segment": LATENCY_SEGMENT_FMT.format(idx), "seq": seq, "k": k,
                    "rad": sign * rad, "start_rel_yaw": 0.0 if sign > 0 else rad,
                    "split": "fit" if k % 2 == 1 else "heldout"})
    return out


# ------------------------------------------------------------------ survey

def survey_headings(n: int = N_HEADINGS) -> list[float]:
    return [wrap(2 * math.pi * k / n) for k in range(n)]


def turn_chunks(delta: float, max_rad: float = TURN_MAX_RAD, min_rad: float = 0.03) -> list[float]:
    """Split a yaw change into requests each within the server's per-request limit."""
    delta = wrap(delta)
    if abs(delta) < min_rad:
        return []
    k = int(math.ceil(abs(delta) / max_rad - 1e-9))
    return [delta / k] * k


def walk_chunks(dist: float, lo: float = WALK_MIN_M, hi: float = WALK_MAX_M) -> list[float]:
    """Forward walk split into requests in [lo, hi]; distances below lo are not walked (returns [])."""
    if dist < lo:
        return []
    k = int(math.ceil(dist / hi - 1e-9))
    return [dist / k] * k


def edge_map(gray: np.ndarray, thresh: float = 40.0) -> np.ndarray:
    """Binary edge map from central-difference gradient magnitude (numpy only, no cv2)."""
    g = gray.astype(np.float32)
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    return np.hypot(gx, gy) > thresh


def image_features(gray: np.ndarray) -> dict:
    """Edge density, texture (fraction of 8x8 tiles with edges) and lateral edge spread (16 column bins)."""
    e = edge_map(gray)
    h, w = e.shape
    th, tw = max(1, h // 8), max(1, w // 8)
    tiles = e[: th * 8, : tw * 8].reshape(8, th, 8, tw).mean(axis=(1, 3))
    cols = e.reshape(h, w).mean(axis=0)
    bins = np.array_split(cols, 16)
    return {"edge_density": float(e.mean()),
            "texture": float((tiles > 0.02).mean()),
            "lateral_spread": float(np.mean([b.mean() > 0.01 for b in bins]))}


def scan_from_cloud(xy: np.ndarray, n_bins: int = 360, max_range: float = 8.0) -> np.ndarray:
    """2D polar free range around the origin: min range per azimuth bin (max_range if empty).

    `xy` are obstacle points already height-filtered and expressed in the origin frame.
    Used as the free-space map (equivalent to /scan from the same cloud, without another node).
    """
    ranges = np.full(n_bins, max_range, np.float64)
    if len(xy) == 0:
        return ranges
    r = np.hypot(xy[:, 0], xy[:, 1])
    a = np.arctan2(xy[:, 1], xy[:, 0])
    b = ((a + math.pi) / (2 * math.pi) * n_bins).astype(int) % n_bins
    np.minimum.at(ranges, b, np.minimum(r, max_range))
    return ranges


def range_at(ranges: np.ndarray, angle: float, half_width: float = math.radians(10)) -> float:
    """Minimum free range within +-half_width of `angle`."""
    n = len(ranges)
    lo = int(math.floor((wrap(angle - half_width) + math.pi) / (2 * math.pi) * n))
    k = max(1, int(math.ceil(2 * half_width / (2 * math.pi) * n)))
    idx = [(lo + i) % n for i in range(k + 1)]
    return float(ranges[idx].min())


def sector_ranges(ranges: np.ndarray, heading: float, fov: float = math.radians(70)) -> np.ndarray:
    n = len(ranges)
    centers = -math.pi + (np.arange(n) + 0.5) * 2 * math.pi / n
    d = np.abs((centers - heading + math.pi) % (2 * math.pi) - math.pi)
    return ranges[d <= fov / 2]


def lidar_features(ranges: np.ndarray, heading: float, max_range: float = 8.0, jump: float = 0.3) -> dict:
    """Depth-discontinuity count and range spread inside the camera's horizontal FOV."""
    s = sector_ranges(ranges, heading)
    s = s[s < max_range]
    if len(s) < 2:
        return {"discontinuities": 0, "range_spread": 0.0, "median_range": max_range}
    return {"discontinuities": int(np.sum(np.abs(np.diff(s)) > jump)),
            "range_spread": float(np.percentile(s, 90) - np.percentile(s, 10)),
            "median_range": float(np.median(s))}


SCORE_WEIGHTS = {"edge_density": 1.0, "texture": 1.0, "discontinuities": 1.0, "range_spread": 1.0}


def score_headings(features: list[dict], weights: dict = SCORE_WEIGHTS) -> list[float]:
    """Feature-richness per heading: min-max normalised features, weighted mean, in [0, 1].

    A heading whose free range ahead is below CLEARANCE_M keeps its score (it can still be looked at)
    but planning never walks toward it.
    """
    if not features:
        return []
    tot = np.zeros(len(features))
    wsum = 0.0
    for k, w in weights.items():
        v = np.array([float(f.get(k, 0.0)) for f in features])
        span = v.max() - v.min()
        tot += w * ((v - v.min()) / span if span > 0 else np.zeros_like(v))
        wsum += w
    return [float(x) for x in tot / wsum]


# ------------------------------------------------------------------ viewpoints

@dataclass
class Viewpoint:
    id: str
    index: int                 # 1-based planning order, across all rounds
    split: str                 # fit | heldout (registered rule, fixed at planning time)
    round: int                 # 0 = stage 4, 1..3 = re-plan rounds
    x: float
    y: float
    yaw: float
    target: list = field(default_factory=list)   # [x, y] of the looked-at feature point
    aim: str = "coverage"      # coverage | near_range | lateral_spread | oblique
    score: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def aims_for_weak_axes(weak_axes: list[str] | None) -> list[str]:
    """Which viewpoint property helps which unobservable axis.

    z, pitch: near-range views (vertical structure spans more pixels, depth edges close by).
    yaw, x:   wide lateral edge spread and parallax across the image width.
    y, roll:  oblique views of the same structure at different bearings.
    """
    aims = []
    for a in weak_axes or []:
        a = a.lower()
        if a not in WEAK_AXES:
            continue
        aim = {"z": "near_range", "pitch": "near_range", "yaw": "lateral_spread",
               "x": "lateral_spread", "y": "oblique", "roll": "oblique"}[a]
        if aim not in aims:
            aims.append(aim)
    return aims or ["coverage"]


def path_clear(p0, p1, obstacles: np.ndarray, clearance: float = CLEARANCE_M) -> bool:
    """True if no obstacle point lies within `clearance` of the straight segment p0 -> p1."""
    if len(obstacles) == 0:
        return True
    a = np.asarray(p0, float)
    b = np.asarray(p1, float)
    ab = b - a
    L2 = float(ab @ ab)
    t = np.zeros(len(obstacles)) if L2 == 0 else np.clip(((obstacles - a) @ ab) / L2, 0, 1)
    d = np.linalg.norm(obstacles - (a + t[:, None] * ab), axis=1)
    return bool(d.min() > clearance)


def candidate_positions(ranges: np.ndarray, geofence_m: float = GEOFENCE_M, margin: float = GEOFENCE_MARGIN_M,
                        clearance: float = CLEARANCE_M, radii=(0.0, 0.4, 0.8, 1.2, 1.6, 2.0),
                        n_ang: int = 16, obstacles: np.ndarray | None = None) -> list[tuple[float, float]]:
    """Positions reachable straight from the origin through LiDAR free space, inside geofence - margin.

    With `obstacles` (origin-frame xy points) the straight path from the origin and the position itself
    keep `clearance` to every point; without, the polar free range is used.
    """
    out = []
    for r in radii:
        if r > geofence_m - margin:
            continue
        angs = [0.0] if r == 0 else [2 * math.pi * k / n_ang for k in range(n_ang)]
        for a in angs:
            p = (r * math.cos(a), r * math.sin(a))
            if obstacles is not None and len(obstacles):
                if path_clear((0.0, 0.0), p, obstacles, clearance):
                    out.append(p)
            elif r == 0 or r <= range_at(ranges, a) - clearance:
                out.append(p)
    return out


def plan_viewpoints(heading_scores: list[float], heading_feats: list[dict], ranges: np.ndarray, n: int,
                    existing: list[Viewpoint], round_no: int = 0, weak_axes: list[str] | None = None,
                    geofence_m: float = GEOFENCE_M, obstacles: np.ndarray | None = None) -> list[Viewpoint]:
    """Greedy, deterministic viewpoint selection.

    Candidates: positions in free space inside the geofence, each looking at the feature point of one
    survey heading (median LiDAR range along that heading). Score = heading richness + aim bonus
    (weak-axis driven) + diversity from already chosen views. The split label comes from the global
    planning index (`split_label`) and is fixed here, before any data of the viewpoint exists.
    """
    heads = survey_headings(len(heading_scores))
    aims = aims_for_weak_axes(weak_axes)
    obstacles = np.zeros((0, 2)) if obstacles is None else obstacles
    targets = []
    for k, h in enumerate(heads):
        d = float(heading_feats[k].get("median_range", 3.0))
        targets.append((k, (d * math.cos(h), d * math.sin(h)), d))
    cands = []
    for (cx, cy) in candidate_positions(ranges, geofence_m=geofence_m, obstacles=obstacles):
        for k, (tx, ty), _ in targets:
            vx, vy = tx - cx, ty - cy
            dist = math.hypot(vx, vy)
            if dist < MIN_VIEW_DIST_M:
                continue
            yaw = math.atan2(vy, vx)
            bearing_change = abs(wrap(yaw - heads[k]))   # 0 when looking along the survey ray
            if bearing_change > math.radians(60):       # target surface seen too obliquely to match
                continue
            base = heading_scores[k]
            lat = heading_feats[k].get("lateral_spread", 0.0)
            bonus = {"coverage": 0.0,
                     "near_range": max(0.0, 1.0 - abs(dist - 1.1) / 0.6),
                     "lateral_spread": float(lat) + 0.5 * min(1.0, dist / 3.0),
                     "oblique": min(1.0, bearing_change / math.radians(40))}
            for aim in aims:
                cands.append({"x": cx, "y": cy, "yaw": yaw, "k": k, "target": [tx, ty], "aim": aim,
                              "s": base + bonus[aim]})
    chosen: list[Viewpoint] = []
    prior = list(existing)
    next_index = max([v.index for v in existing], default=0) + 1

    def sep(c, v) -> float:
        return math.hypot(c["x"] - v.x, c["y"] - v.y) / 0.5 + abs(wrap(c["yaw"] - v.yaw)) / math.radians(30)

    for _ in range(n):
        best, best_s = None, -1e9
        for i, c in enumerate(cands):
            others = prior + chosen
            dmin = min((sep(c, v) for v in others), default=4.0)
            if dmin < 1.0:   # duplicate of an existing view (< 0.5 m and < 30 deg together)
                continue
            s = c["s"] + 0.25 * min(dmin, 4.0)
            if s > best_s + 1e-12:   # strict: earliest candidate wins ties -> deterministic
                best, best_s = i, s
        if best is None:
            break
        c = cands.pop(best)
        idx = next_index + len(chosen)
        chosen.append(Viewpoint(id=f"V{idx:02d}", index=idx, split=split_label(idx), round=round_no,
                                x=q4(c["x"]), y=q4(c["y"]), yaw=q4(wrap(c["yaw"])),
                                target=[q4(t) for t in c["target"]], aim=c["aim"], score=round(best_s, 4)))
    return chosen


def legs_to(pose: tuple[float, float, float], vp: Viewpoint, obstacles: np.ndarray | None = None) -> list[dict]:
    """Primitive requests (relative) that take the base from `pose` to the viewpoint pose.

    Direct if the straight path is clear, else via the origin (both radial legs are in free space by
    construction of the candidates). Computed from the *current* pose, so a repeated step after a
    crash only moves what is left.
    """
    obstacles = np.zeros((0, 2)) if obstacles is None else obstacles
    x, y, yaw = pose
    waypoints = [(vp.x, vp.y)]
    if not path_clear((x, y), (vp.x, vp.y), obstacles) and math.hypot(x, y) > 1e-6:
        waypoints = [(0.0, 0.0), (vp.x, vp.y)]
    reqs: list[dict] = []
    for wx, wy in waypoints:
        d = math.hypot(wx - x, wy - y)
        if d >= ARRIVE_M:
            heading = math.atan2(wy - y, wx - x)
            reqs += [{"kind": "turn", "args": {"rad": q4(t)}} for t in turn_chunks(heading - yaw)]
            reqs += [{"kind": "walk", "args": {"m": q4(m)}} for m in walk_chunks(d)]
            x, y, yaw = wx, wy, heading
    reqs += [{"kind": "turn", "args": {"rad": q4(t)}} for t in turn_chunks(vp.yaw - yaw)]
    return reqs


def predicted_end(pose: tuple[float, float, float], reqs: list[dict]) -> tuple[float, float, float]:
    x, y, yaw = pose
    for r in reqs:
        if r["kind"] == "turn":
            yaw = wrap(yaw + r["args"]["rad"])
        elif r["kind"] == "walk":
            x += r["args"]["m"] * math.cos(yaw)
            y += r["args"]["m"] * math.sin(yaw)
    return x, y, yaw


def inside_geofence(x: float, y: float, geofence_m: float = GEOFENCE_M) -> bool:
    return math.hypot(x, y) <= geofence_m
