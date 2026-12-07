# Pre-registration: targetless camera-LiDAR extrinsics and camera latency (autonomous session)

Registered 2026-12-07, before any autonomous-session data exists. The procedure
is `run_lab.sh autonomous` (stages 2 to 6, `docs/autonomous_lab.md`). The tools
are `scripts/calib/targetless/` and `scripts/calib/latency_from_capture.py`.
Thresholds below are also code constants pinned by tests. They do not change
after the first session; a deviation is written into the results, not edited
in here.

## Background

Measured intrinsics passed on 2026-10-15 and stay fixed here. Two earlier
extrinsics attempts did not reach a calibration. The single-view edge fit
(`extrinsics_from_capture.py`) exited 2 on all 15 static scenes. The pole fit
met leave-one-out but not its held-out bar (`pole-extrinsics.md`). The
silhouette-edge acceptance check could not tell the fitted pose from poses 5
to 8 degrees off. So a bar that cannot discriminate is itself a failure here:
every acceptance below includes its own power check. Every earlier capture was
taken from one robot pose. This session collects many poses, chosen by the
robot itself.

## Claims

C1 (extrinsics). A 6-DOF camera pose in `base_link`, fitted only on the
session's `fit` viewpoints, aligns accumulated LiDAR geometry with image
edges on the session's `heldout` viewpoints. It does so well enough to pass
H1 to H3.

C2 (latency). The camera-to-odometry stamp lag fitted on the `fit` turns
predicts the lag on the `heldout` turns.

Both are claims of **geometric consistency**. Neither is a claim of absolute
accuracy. No independent physical measurement is taken in this session. Each
result says so and records absolute accuracy as
`not measurable without external ground truth`.

## Data and split

- Viewpoints: the robot plans them from its own survey (stage 2). Each one is
  labelled `fit` or `heldout` in `split.json` when it is planned, before any
  of its data is recorded. The rule is deterministic: viewpoints are ordered
  by planning time, and every third one is `heldout`, starting with the
  second. Re-planned viewpoints in later rounds follow the same rule. There
  are at least 3 `heldout` viewpoints.
- Each viewpoint is a static segment: robot standing still, 4 s, all frames
  and clouds. A short moving segment (bounded walk or turn) is recorded
  between viewpoints. Moving segments are used only for the rotation-from-motion
  estimate R1. They are never used for held-out scoring.
- Latency turns: a fixed sequence of 8 bounded turns (+-0.6 rad, alternating).
  Odd turns are `fit` and even turns are `heldout`.

## Method (fixed)

- R1, rotation from motion, independent of the LiDAR. Camera relative
  rotations come from the essential matrix (RANSAC) between frames of moving
  segments. Odometry gives the matching base rotations, and forward walks
  give translation directions. R1 is the Wahba solution aligning rotation axes
  and walk directions.
- E1, direct alignment, 6 DOF. For each `fit` viewpoint, clouds are
  accumulated in `odom` (the robot is still), and depth discontinuities are
  extracted in the camera's own range image, with occlusion handled as in
  `lidar_depth_node`. The objective is the mean truncated (20 px) distance
  from projected discontinuity points to image edges (Canny on the median
  frame), summed over viewpoints. Starts are R1 with nominal translation,
  the nominal pose, and four perturbed starts.
- Observability: numerical Hessian of the E1 objective at the optimum, and
  per-axis contrast (objective rise at +-1 deg and +-2 cm) against the
  bootstrap standard error over `fit` viewpoints. An axis whose contrast is
  below 3 standard errors is *unobservable* in this data.

## Acceptance (evaluated on `heldout` only)

| id | check | PASS |
|---|---|---|
| H1 | discrimination (power) | on `heldout` viewpoints, the fitted pose scores lower than each of 12 perturbed poses (+-1 deg roll, pitch, yaw; +-3 cm x, y, z) in >= 95 % of 2,000 paired bootstrap resamples over viewpoints (`numpy.random.default_rng(20261207)`) |
| H2 | held-out alignment | median truncated edge distance <= 3.0 px, and <= 0.5x the nominal pose's value on the same viewpoints |
| H3 | stability and ambiguity | fits from the 6 starts and from 5 bootstrap subsets of `fit` viewpoints agree within 0.3 deg and 2 cm (max pairwise). No distinct local optimum (more than 1 deg or 3 cm away) scores within 5 % of the best |
| L1 | latency gates | `latency_from_capture.py` gates (yaw-rate RMS >= 0.2 rad/s, peak correlation >= 0.6, lag not on the search edge) pass on both turn sets |
| L2 | latency held-out | the fit lag and the held-out lag differ by <= 10 ms |

Reported but never gating:

- The rotation difference between R1 and E1. A nonzero value is expected,
  because R1 is relative to the base and E1 is relative to the LiDAR cloud.
  It bounds the LiDAR-to-base mount error.
- The difference from the 2026-10-19 pole candidate. That candidate's
  positions came from tape, so it is the nearest thing to external evidence,
  but it is a reference, not ground truth.

## Budgets, failure and kill criterion

- Insufficient data (an unobservable axis, H3 ambiguity, or fewer than 3
  valid `heldout` viewpoints) triggers up to 3 more viewpoint rounds. Each
  round adds at most 6 viewpoints, aimed at the weak axis.
- A failed H1 or H2 is not retried by tuning anything. Data can be added only
  through the insufficient-data path above. If the bars still fail after the
  budget, the result is FAIL with every number, and the session goes on to
  the stages that do not need calibration (latency, clockab).
- On PASS, the session writes its own `front_camera_extrinsics.yaml` with
  `nominal: false` under `results/`. The repository defaults change only in a
  separate reviewed commit.
- Latency: L1 failure allows up to 2 more turn sequences. L2 failure is a
  FAIL, recorded with both lags.

## Development data (not evidence for C1 or C2)

Before the session, the tools are developed and tested on:

- synthetic multi-view captures with known extrinsics;
- the 2026-10-13 chair bag, driven by remote;
- the 2026-10-15 static scenes.

Numbers from these appear in the development notes only. They never stand in
for the session result.
