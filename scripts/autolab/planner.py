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


def obstacle_set(xy: np.ndarray, voxel: float = 0.05) -> np.ndarray:
    """Planning obstacles: one point per occupied voxel (voxel centre). Keeps every occupied cell, so a thin
    object survives (a random 20000-point subsample kept 1 of 77 returns of a 0.5 m object in live session
    20261208T181651Z). Clearance error <= voxel / sqrt(2)."""
    if xy is None or len(xy) == 0:
        return np.zeros((0, 2))
    q = np.unique(np.floor(np.asarray(xy, float) / voxel).astype(np.int64), axis=0)
    return (q + 0.5) * voxel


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
    route: list = field(default_factory=list)   # planned waypoints [[x, y], ...] from the plan start
    area: int = 0              # observation area (0 = start; k = k-th relocation); x, y are in that area's origin frame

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


# ------------------------------------------------------------------ traversability (footprint aware)
# Root cause of the empty plans in live sessions 20261208T010332Z, 181221Z and 181651Z: every candidate path
# started at the robot's own position and had to keep CLEARANCE_M to every LiDAR point, so one return closer
# than 0.9 m to where the robot already stood (0.53 m in 181651Z, a single point) removed every candidate.
# The grid below separates what the body needs (footprint + margin, HARD_CLEARANCE_M) from the preferred
# working clearance (CLEARANCE_M), and lets a path leave a tight start without ever getting closer to an
# obstacle than the robot already is.
FOOTPRINT_R_M = 0.40           # GO2 body ~0.70 x 0.31 m: circumscribed half-diagonal 0.38 m, rounded up
HARD_CLEARANCE_M = 0.50        # base centre never planned closer than this to any return (footprint + 0.10)
ESCAPE_M = 0.8                 # within this distance of the start a path may use clearance < CLEARANCE_M ...
ESCAPE_SLACK_M = 0.05          # ... but never below (start clearance - slack) and never below HARD_CLEARANCE_M
GRID_RES_M = 0.10
CAM_X_M, CAM_Z_M = 0.30, 0.40  # ASSUMPTION: front camera ~0.30 m ahead of base, ~0.40 m above floor (ranking only)
CAM_HFOV = math.radians(70)
VIEW_RANGE_M = (0.6, 6.0)
STRUCT_Z_M = (0.25, 0.65, 1.05)  # heights sampled on each obstacle column (survey keeps xy in 0.15-1.2 m band)
MIN_VISIBLE = 30               # a view with fewer visible structure points carries no calibration information
LATTICE_M = 0.30               # candidate positions on this lattice of reachable cells
N_YAWS = 16
TRAVEL_COST_PER_M = 0.02
MIN_PLANNED = 9                # split rule: 9 planned views give 6 fit + 3 heldout (MIN_HELDOUT each)


class Traversability:
    """Occupancy-derived clearance grid around the session origin and a route search from a start pose.

    A cell is *observed free* when it lies inside the LiDAR free range of the survey scan (bearing from the
    origin), *allowed* when observed free, inside geofence - margin and its clearance >= HARD_CLEARANCE_M.
    Routes (8-connected Dijkstra from `start`) may enter a cell with clearance < CLEARANCE_M only within
    ESCAPE_M of the start and only if its clearance >= max(HARD, start clearance - slack) clipped to CLEARANCE_M.
    """

    def __init__(self, obstacles: np.ndarray, ranges: np.ndarray, start=(0.0, 0.0), geofence_m: float = GEOFENCE_M,
                 margin: float = GEOFENCE_MARGIN_M, res: float = GRID_RES_M, scans: list | None = None,
                 anchor=(0.0, 0.0)):
        self.obst = np.zeros((0, 2)) if obstacles is None or len(obstacles) == 0 else np.asarray(obstacles, float)
        self.ranges = np.asarray(ranges, float)
        self.res = res
        self.lim = geofence_m - margin
        n = int(math.ceil(geofence_m / res))
        self.n = 2 * n + 1
        c = (np.arange(self.n) - n) * res
        self.cx, self.cy = np.meshgrid(c, c, indexing="ij")
        pts = np.column_stack([self.cx.ravel(), self.cy.ravel()])
        self.clr = self._clearance(pts).reshape(self.n, self.n)
        r = np.hypot(self.cx, self.cy)
        # Observed free = inside the free range of at least one scan (survey scan at the origin, plus scans
        # taken later at viewpoints). Everything else is unknown and never traversable.
        self.observed = np.zeros_like(r, bool)
        for sx, sy, rg in [(0.0, 0.0, self.ranges)] + list(scans or []):
            rg = np.asarray(rg, float)
            rr = np.hypot(self.cx - sx, self.cy - sy)
            a = np.arctan2(self.cy - sy, self.cx - sx)
            nb = len(rg)
            b = (((a + math.pi) / (2 * math.pi)) * nb).astype(int) % nb
            self.observed |= (rr <= rg[b] - res) | (rr < res)
        self.allowed = self.observed & (r <= self.lim) & (self.clr >= HARD_CLEARANCE_M)
        self.start = (float(start[0]), float(start[1]))
        self.start_clr = float(self._clearance(np.array([self.start]))[0])
        # Escape zones: around the start (where the robot is now) and around the area origin (where it stood for
        # the survey). Inside either, cells down to that point's own clearance - slack are usable.
        self.zones = []
        for zx, zy in (self.start, (float(anchor[0]), float(anchor[1]))):
            zc = float(self._clearance(np.array([[zx, zy]]))[0])
            self.zones.append((zx, zy, min(CLEARANCE_M, max(HARD_CLEARANCE_M, zc - ESCAPE_SLACK_M))))
        self.dist = None
        self._search()

    def _clearance(self, pts: np.ndarray) -> np.ndarray:
        if len(self.obst) == 0:
            return np.full(len(pts), 99.0)
        out = np.empty(len(pts))
        for i in range(0, len(pts), 512):
            d = pts[i:i + 512, None, :] - self.obst[None, :, :]
            out[i:i + 512] = np.sqrt((d ** 2).sum(-1)).min(1)
        return out

    def cell(self, x: float, y: float) -> tuple[int, int]:
        h = (self.n - 1) // 2
        return int(round(x / self.res)) + h, int(round(y / self.res)) + h

    def xy(self, i: int, j: int) -> tuple[float, float]:
        return float(self.cx[i, j]), float(self.cy[i, j])

    def inside(self, i: int, j: int) -> bool:
        return 0 <= i < self.n and 0 <= j < self.n

    def escape_floor(self) -> float:
        return min(CLEARANCE_M, max(HARD_CLEARANCE_M, self.start_clr - ESCAPE_SLACK_M))

    def enterable(self, i: int, j: int) -> bool:
        if not self.inside(i, j) or not self.allowed[i, j]:
            return False
        if self.clr[i, j] >= CLEARANCE_M:
            return True
        return self.clr[i, j] >= self.zone_floor(*self.xy(i, j))

    def zone_floor(self, x: float, y: float) -> float:
        """Lowest usable clearance at (x, y): CLEARANCE_M outside every escape zone, else the zone's floor."""
        f = CLEARANCE_M
        for zx, zy, zf in self.zones:
            if math.hypot(x - zx, y - zy) <= ESCAPE_M:
                f = min(f, zf)
        return f

    def _search(self) -> None:
        import heapq
        INF = float("inf")
        self.dist = np.full((self.n, self.n), INF)
        self.parent = -np.ones((self.n, self.n, 2), int)
        si, sj = self.cell(*self.start)
        if not self.inside(si, sj):
            return
        self.dist[si, sj] = 0.0
        pq = [(0.0, si, sj)]
        steps = [(di, dj, math.hypot(di, dj) * self.res) for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]
        while pq:
            d, i, j = heapq.heappop(pq)
            if d > self.dist[i, j]:
                continue
            for di, dj, L in steps:
                a, b = i + di, j + dj
                if not self.enterable(a, b):
                    continue
                nd = d + L * (1.0 + 2.0 * max(0.0, CLEARANCE_M - self.clr[a, b]))
                if nd < self.dist[a, b] - 1e-12:
                    self.dist[a, b] = nd
                    self.parent[a, b] = (i, j)
                    heapq.heappush(pq, (nd, a, b))

    def reachable(self, x: float, y: float) -> bool:
        i, j = self.cell(x, y)
        return self.inside(i, j) and math.isfinite(self.dist[i, j])

    def segment_ok(self, p0, p1, step: float = 0.05) -> bool:
        L = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        k = max(1, int(math.ceil(L / step)))
        for t in np.linspace(0, 1, k + 1):
            i, j = self.cell(p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1]))
            if not (self.inside(i, j) and math.isfinite(self.dist[i, j])):
                return False
        return True

    def route(self, x: float, y: float) -> list[tuple[float, float]] | None:
        """Waypoints from the start to (x, y) (start excluded, goal included), line-of-sight simplified."""
        i, j = self.cell(x, y)
        if not (self.inside(i, j) and math.isfinite(self.dist[i, j])):
            return None
        cells = []
        while (i, j) != tuple(self.cell(*self.start)):
            cells.append(self.xy(i, j))
            i, j = self.parent[i, j]
            if i < 0:
                return None
        cells = cells[::-1]
        if not cells:
            return []
        cells[-1] = (x, y)
        out, cur, k = [], self.start, 0
        while k < len(cells):
            far = k
            for m in range(len(cells) - 1, k - 1, -1):
                if self.segment_ok(cur, cells[m]):
                    far = m
                    break
            out.append(cells[far])
            cur, k = cells[far], far + 1
        return out


def parse_blocked_point(reason: str):
    """Base-frame (x, y) of the return named in a server clearance refusal ('nearest x=-0.25 y=-0.33'), or None."""
    import re
    m = re.search(r"x=(-?[0-9.]+)\s+y=(-?[0-9.]+)", reason or "")
    return None if m is None else (float(m.group(1)), float(m.group(2)))


BODY_L_M, BODY_W_M = 0.70, 0.31          # GO2 body rectangle for the swept-footprint check
SWEPT_MARGIN_M = 0.05


def swept_collision(points: np.ndarray, pose, req: dict) -> int:
    """Returns inside the area the body sweeps for one primitive request from `pose` (origin frame), inflated by
    SWEPT_MARGIN_M. walk: body rectangle swept along the walk; backup: the same, backwards; turn: the disc of
    the rotating body. Independent of the clearance grid: the last check before a request is sent."""
    if points is None or len(points) == 0:
        return 0
    x, y, yaw = pose
    d = np.asarray(points, float) - np.array([x, y])
    if req["kind"] == "turn":
        r = math.hypot(BODY_L_M / 2, BODY_W_M / 2) + SWEPT_MARGIN_M
        return int((np.hypot(d[:, 0], d[:, 1]) <= r).sum())
    if req["kind"] not in ("walk", "backup"):
        return 0
    m = float(req["args"]["m"]) * (1.0 if req["kind"] == "walk" else -1.0)
    c, s = math.cos(yaw), math.sin(yaw)
    along = c * d[:, 0] + s * d[:, 1]
    across = -s * d[:, 0] + c * d[:, 1]
    lo, hi = min(0.0, m) - BODY_L_M / 2 - SWEPT_MARGIN_M, max(0.0, m) + BODY_L_M / 2 + SWEPT_MARGIN_M
    return int(((along >= lo) & (along <= hi) & (np.abs(across) <= BODY_W_M / 2 + SWEPT_MARGIN_M)).sum())


def route_length(start, route) -> float:
    p, L = start, 0.0
    for q in route:
        L += math.hypot(q[0] - p[0], q[1] - p[1])
        p = q
    return L


def route_min_clearance(start, route, obstacles: np.ndarray, step: float = 0.05) -> float:
    """Smallest distance from any point of the route polyline to any obstacle point (raw check, no grid)."""
    if obstacles is None or len(obstacles) == 0:
        return 99.0
    pts, p = [np.asarray(start, float)], start
    for q in route:
        L = math.hypot(q[0] - p[0], q[1] - p[1])
        k = max(1, int(math.ceil(L / step)))
        for t in np.linspace(0, 1, k + 1)[1:]:
            pts.append(np.array([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]))
        p = q
    P_ = np.array(pts)
    best = 99.0
    for i in range(0, len(P_), 256):
        d = P_[i:i + 256, None, :] - obstacles[None, :, :]
        best = min(best, float(np.sqrt((d ** 2).sum(-1)).min()))
    return best


# ------------------------------------------------------------------ calibration information
def structure_points(obstacles: np.ndarray, voxel: float = 0.05, max_pts: int = 2500) -> np.ndarray:
    """Deduplicated obstacle columns (xy) used as the visible structure for information scoring."""
    if obstacles is None or len(obstacles) == 0:
        return np.zeros((0, 2))
    q = np.unique(np.round(np.asarray(obstacles) / voxel).astype(np.int64), axis=0) * voxel
    if len(q) > max_pts:
        q = q[np.random.default_rng(0).choice(len(q), max_pts, replace=False)]
    return q.astype(float)


def visible_from(struct: np.ndarray, x: float, y: float, n_bins: int = 360, tol: float = 0.10):
    """Structure points that are the first return in their bearing bin seen from (x, y), with an edge flag
    (depth discontinuity > 0.3 m to a neighbouring bin): targetless calibration aligns depth edges."""
    if len(struct) == 0:
        return np.zeros(0, bool), np.zeros(0, bool)
    d = struct - np.array([x, y])
    r = np.hypot(d[:, 0], d[:, 1])
    a = np.arctan2(d[:, 1], d[:, 0])
    b = ((a + math.pi) / (2 * math.pi) * n_bins).astype(int) % n_bins
    m = np.full(n_bins, np.inf)
    np.minimum.at(m, b, r)
    vis = r <= m[b] + tol
    mm = np.where(np.isfinite(m), m, 20.0)
    jump = np.maximum(np.abs(mm - np.roll(mm, 1)), np.abs(mm - np.roll(mm, -1))) > 0.3
    return vis, jump[b]


def view_information(struct: np.ndarray, weights: np.ndarray, x: float, y: float, yaw: float,
                     vis=None, edge=None) -> tuple[np.ndarray, int, list]:
    """6x6 Fisher information of the camera-LiDAR extrinsic (base frame: roll, pitch, yaw, x, y, z) from one
    static view: sum over visible structure points of w * J^T J, J = d(normalised pixel)/d(perturbation)."""
    if vis is None:
        vis, edge = visible_from(struct, x, y)
    c, s = math.cos(yaw), math.sin(yaw)
    cx, cy = x + CAM_X_M * c, y + CAM_X_M * s
    d = struct[vis] - np.array([cx, cy])
    fwd = c * d[:, 0] + s * d[:, 1]
    left = -s * d[:, 0] + c * d[:, 1]
    rng = np.hypot(fwd, left)
    keep = (fwd > 0) & (np.abs(np.arctan2(left, fwd)) <= CAM_HFOV / 2) & (rng >= VIEW_RANGE_M[0]) & (rng <= VIEW_RANGE_M[1])
    if keep.sum() == 0:
        return np.zeros((6, 6)), 0, [x, y]
    w = weights[vis][keep] * np.where(edge[vis][keep], 1.0, 0.3)
    f, l = fwd[keep], left[keep]
    I = np.zeros((6, 6))
    for z in STRUCT_Z_M:
        up = np.full_like(f, z - CAM_Z_M)
        X, Y, Z = -l, -up, f                         # camera frame: x right, y down, z forward
        iz = 1.0 / Z
        Ju = np.stack([iz, 0 * iz, -X * iz * iz], 1)
        Jv = np.stack([0 * iz, iz, -Y * iz * iz], 1)
        P3 = np.stack([X, Y, Z], 1)

        def full(Jp):  # d pix / d [omega, t] in camera frame: Jp @ [-[p]x | I]
            cr = np.stack([Jp[:, 1] * P3[:, 2] - Jp[:, 2] * P3[:, 1],
                           Jp[:, 2] * P3[:, 0] - Jp[:, 0] * P3[:, 2],
                           Jp[:, 0] * P3[:, 1] - Jp[:, 1] * P3[:, 0]], 1)
            return np.concatenate([cr, Jp], 1)
        for J in (full(Ju), full(Jv)):
            I += (J * w[:, None]).T @ J
    R = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float)   # base -> camera axes
    B = np.zeros((6, 6))
    B[:3, :3] = R
    B[3:, 3:] = R
    I = B.T @ I @ B
    tgt = struct[vis][keep].mean(0)
    return I, int(keep.sum()), [float(tgt[0]), float(tgt[1])]


AXIS_INDEX = {"roll": 0, "pitch": 1, "yaw": 2, "x": 3, "y": 4, "z": 5}


def point_weights(struct: np.ndarray, heading_scores: list[float]) -> np.ndarray:
    """Image richness of the survey heading a structure point lies in (0.5 .. 1.5)."""
    if len(struct) == 0 or not heading_scores:
        return np.ones(len(struct))
    n = len(heading_scores)
    a = np.arctan2(struct[:, 1], struct[:, 0])
    k = np.round(a / (2 * math.pi / n)).astype(int) % n
    return 0.5 + np.array(heading_scores)[k]


def plan_viewpoints(heading_scores: list[float], heading_feats: list[dict], ranges: np.ndarray, n: int,
                    existing: list[Viewpoint], round_no: int = 0, weak_axes: list[str] | None = None,
                    geofence_m: float = GEOFENCE_M, obstacles: np.ndarray | None = None,
                    start=(0.0, 0.0), trav: "Traversability | None" = None, first_index: int | None = None,
                    area: int = 0) -> list[Viewpoint]:
    """Greedy D-optimal viewpoint selection over reachable, footprint-safe poses.

    Candidates: lattice cells reachable from `start` (Traversability) whose clearance >= CLEARANCE_M (or, within
    ESCAPE_M of the start, >= the escape floor: never closer to an obstacle than the robot already is), plus the
    start cell itself (in-place views, turn-sweep safe when its clearance >= HARD_CLEARANCE_M), x N_YAWS yaws.
    Score: log det gain of the accumulated extrinsic information (+ weak-axis diagonal gain on re-plan rounds),
    minus a small travel cost. Duplicates (< 0.5 m and < 30 deg together) are skipped. The split label comes
    from the global planning index (`split_label`) and is fixed here, before any data of the viewpoint exists.
    """
    obstacles = np.zeros((0, 2)) if obstacles is None else np.asarray(obstacles, float)
    trav = trav or Traversability(obstacles, ranges, start=start, geofence_m=geofence_m)
    struct = structure_points(obstacles)
    wts = point_weights(struct, heading_scores)
    weak = [AXIS_INDEX[a.lower()] for a in (weak_axes or []) if a.lower() in AXIS_INDEX]
    step = max(1, int(round(LATTICE_M / trav.res)))
    pos = []
    si, sj = trav.cell(*trav.start)
    if trav.inside(si, sj) and trav.start_clr >= HARD_CLEARANCE_M:
        pos.append((trav.start, 0.0))
    for i in range(si % step, trav.n, step):          # lattice aligned on the start cell
        for j in range(sj % step, trav.n, step):
            if (i, j) == (si, sj) or not math.isfinite(trav.dist[i, j]):
                continue
            if trav.clr[i, j] >= trav.zone_floor(*trav.xy(i, j)):
                pos.append((trav.xy(i, j), float(trav.dist[i, j])))
    cands = []
    for (px, py), cost in pos:
        vis, edge = visible_from(struct, px, py)
        for k in range(N_YAWS):
            yaw = wrap(2 * math.pi * k / N_YAWS)
            I, nv, tgt = view_information(struct, wts, px, py, yaw, vis, edge)
            if nv < MIN_VISIBLE:
                continue
            cands.append({"x": px, "y": py, "yaw": yaw, "I": I, "nv": nv, "target": tgt, "cost": cost})
    if not cands:
        return []
    prior = np.diag(np.maximum(np.mean([np.diag(c["I"]) for c in cands], 0), 1e-9)) * 0.01
    A = prior.copy()
    for v in existing:   # information already collected (or planned) by earlier viewpoints
        vv, ee = visible_from(struct, v.x, v.y)
        A += view_information(struct, wts, v.x, v.y, v.yaw, vv, ee)[0]
    chosen: list[Viewpoint] = []
    next_index = first_index if first_index is not None else max([v.index for v in existing], default=0) + 1

    def sep(c, v) -> float:
        return math.hypot(c["x"] - v.x, c["y"] - v.y) / 0.5 + abs(wrap(c["yaw"] - v.yaw)) / math.radians(30)

    for _ in range(n):
        best, best_s = None, -1e18
        ld0 = np.linalg.slogdet(A)[1]
        for i, c in enumerate(cands):
            if min((sep(c, v) for v in list(existing) + chosen), default=4.0) < 1.0:
                continue
            B = A + c["I"]
            s = np.linalg.slogdet(B)[1] - ld0
            s += sum(math.log(B[a, a] / A[a, a]) for a in weak)
            s -= TRAVEL_COST_PER_M * c["cost"]
            if s > best_s + 1e-12:   # strict: earliest candidate wins ties -> deterministic
                best, best_s = i, s
        if best is None:
            break
        c = cands.pop(best)
        A = A + c["I"]
        idx = next_index + len(chosen)
        route = trav.route(c["x"], c["y"]) or []
        chosen.append(Viewpoint(id=f"V{idx:02d}", index=idx, split=split_label(idx), round=round_no,
                                x=q4(c["x"]), y=q4(c["y"]), yaw=q4(wrap(c["yaw"])),
                                target=[q4(t) for t in c["target"]],
                                aim="info_gain" if not weak else "weak:" + ",".join(weak_axes),
                                score=round(best_s, 4), route=[[q4(a), q4(b)] for a, b in route], area=area))
    return chosen


def visit_order(vps: list[Viewpoint], trav: "Traversability") -> list[Viewpoint]:
    """Execution order (the split stays fixed by planning index): views inside the start's escape zone (clearance
    below CLEARANCE_M, reachable only while the robot is still near the start) first, nearest first; then the
    rest greedily nearest-neighbour from the last position."""
    def low(v):
        i, j = trav.cell(v.x, v.y)
        return trav.inside(i, j) and trav.clr[i, j] < CLEARANCE_M
    first = sorted([v for v in vps if low(v)], key=lambda v: (math.hypot(v.x - trav.start[0], v.y - trav.start[1]), v.index))
    rest = [v for v in vps if not low(v)]
    out, p = list(first), (first[-1].x, first[-1].y) if first else trav.start
    while rest:
        k = min(range(len(rest)), key=lambda i: (math.hypot(rest[i].x - p[0], rest[i].y - p[1]), rest[i].index))
        v = rest.pop(k)
        out.append(v)
        p = (v.x, v.y)
    return out


def relocation_target(trav: Traversability, avoid: list, min_m: float = 0.8, max_m: float = 2.0):
    """Alternative observation area: a reachable cell with working clearance, min_m..max_m from the start,
    at least 1.0 m from every earlier origin in `avoid`; prefers open space (clearance, capped) and distance."""
    best = None
    for i in range(trav.n):
        for j in range(trav.n):
            if not math.isfinite(trav.dist[i, j]) or trav.clr[i, j] < CLEARANCE_M:
                continue
            x, y = trav.xy(i, j)
            d = math.hypot(x - trav.start[0], y - trav.start[1])
            if not min_m <= d <= max_m or any(math.hypot(x - a[0], y - a[1]) < 1.0 for a in avoid):
                continue
            s = min(trav.clr[i, j], 2.0) + 0.5 * d
            if best is None or s > best[0] + 1e-12:
                best = (s, x, y)
    if best is None:
        return None
    route = trav.route(best[1], best[2])
    return None if not route else {"x": best[1], "y": best[2], "route": route, "score": round(best[0], 3)}


def legs_along(pose: tuple[float, float, float], route: list, final_yaw: float | None) -> list[dict]:
    """Primitive requests that follow `route` (waypoints, origin frame) from `pose`, then face final_yaw."""
    x, y, yaw = pose
    reqs: list[dict] = []
    for wx, wy in route:
        d = math.hypot(wx - x, wy - y)
        if d >= ARRIVE_M:
            heading = math.atan2(wy - y, wx - x)
            reqs += [{"kind": "turn", "args": {"rad": q4(t)}} for t in turn_chunks(heading - yaw)]
            reqs += [{"kind": "walk", "args": {"m": q4(m)}} for m in walk_chunks(d)]
            x, y, yaw = wx, wy, heading
    if final_yaw is not None:
        reqs += [{"kind": "turn", "args": {"rad": q4(t)}} for t in turn_chunks(final_yaw - yaw)]
    return reqs


def legs_route(trav: "Traversability", vp: Viewpoint) -> list:
    """Route from trav.start to the viewpoint position (searched), else its planned route, else straight."""
    r = trav.route(vp.x, vp.y)
    if r is None:
        r = [tuple(p) for p in (vp.route or [])] or [(vp.x, vp.y)]
    return r


def legs_to(pose: tuple[float, float, float], vp: Viewpoint, obstacles: np.ndarray | None = None,
            trav: "Traversability | None" = None) -> list[dict]:
    """Primitive requests from `pose` to the viewpoint: a route searched from the current pose (footprint
    aware) when `trav` is given, else the viewpoint's planned route, else straight. Computed from the
    *current* pose, so a repeated step after a crash only moves what is left."""
    if math.hypot(vp.x - pose[0], vp.y - pose[1]) < ARRIVE_M:
        return legs_along(pose, [], vp.yaw)
    route = None
    if trav is not None:
        route = trav.route(vp.x, vp.y)
    if route is None:
        route = [tuple(p) for p in (vp.route or [])] or [(vp.x, vp.y)]
    return legs_along(pose, route, vp.yaw)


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
