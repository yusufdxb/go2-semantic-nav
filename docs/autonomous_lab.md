# Autonomous lab runner (`run_lab.sh autonomous`)

Status: design contract, 2026-12-07. Nothing here has run on the robot yet.

The operator powers the GO2 on and stays within reach of the emergency stop.
Nothing else is manual: no targets, no tape, no remote driving, no capture
commands. One command on the control machine deploys the runner to the robot
computer, and the runner completes the session there. The runner keeps going
if the control machine's link drops, and it resumes from its last checkpoint.

## Principles

1. **Motion stays in the qualified stack.** The runner never publishes a
   velocity. It sends discrete, bounded requests (turn by an angle, walk a
   distance, stand, sit, and later a Nav2 goal) to `go2_autolab primitive_server`.
   That server executes them with the existing MOSAIC GO2 motion code
   (`Go2Robot` primitives, bridge, shield, guardian lease, e-stop), imported
   from the deployed MOSAIC install, unmodified. The obstacle stop, speed caps,
   the 0.5 s velocity watchdog, the lease expiry and the e-stop work exactly as
   they do for GROOT.
2. **GROOT is never disturbed.** The runner refuses to start while any MOSAIC
   or GROOT process holds the motion lease or runs `mosaic_node`; it never
   stops them. Its own build lives in `~/gsn_ws` and `~/gsn_lab`, not in the
   GROOT tree. Both cannot move the dog at the same time (the guardian fires
   on a second token), so a session needs the dog to itself.
3. **No manufactured ground truth.** Every result is labelled as either
   *geometric consistency* (internal agreement on held-out data) or *absolute
   accuracy* (agreement with an independent physical measurement). Without an
   external measurement, absolute accuracy is recorded as
   `not measurable without external ground truth`, and the session continues.
4. **Calibration and evaluation data never mix.** Each viewpoint is assigned
   to `fit` or `heldout` when it is planned, before any of its data is seen,
   and the assignment is written to the session ledger first.
5. **Bars are fixed before data.** Acceptance thresholds live in
   `docs/preregistration/` and in code constants that the tests pin. A failed
   bar triggers more data within a budget, never a looser bar.

## Pieces

| piece | where | role |
|---|---|---|
| `run_lab.sh autonomous` | control machine | LabLink preflight, deploy, start runner in the background on the Orin, follow its log, pull results, resume on reconnect |
| `autolab_runner.py` | Orin | session state machine, budgets, checkpoints (`session.json`), ledger (`ledger.jsonl`) |
| `primitive_server` (ROS 2 node) | Orin | the only motion path: lease plus `Go2Robot` primitives; bounded request/result topics |
| `capture_recorder.py` | Orin | existing recorder; segments named per viewpoint |
| `scripts/calib/targetless/` | Orin and control machine | targetless camera-LiDAR calibration, observability, held-out evaluation |
| existing tools | Orin | `latency_from_capture.py`, `jetson_lab.sh clockab` (registered, unchanged) |

## Motion interface (primitive_server)

Request, `std_msgs/String` JSON on `/gsn/autolab/primitive_request`:

```json
{"v": 1, "id": "s3-v07-turn", "kind": "turn", "args": {"rad": 0.785}, "deadline_s": 12}
```

Kinds and hard limits, enforced again inside the server:

| kind | args | limit |
|---|---|---|
| `turn` | `rad` | abs <= pi/2 per request |
| `walk` | `m` (positive forward) | 0.10 to 1.0 m per request, through `Go2Robot.start_walk` (odometry-checked, obstacle stop) |
| `backup` | `m` | <= 0.3 m (`backup_max_m`) |
| `stand`, `sit` | none | |
| `hold` | `s` | <= 900 s, robot still, lease kept |
| `nav_goal` | `x`, `y`, `yaw` in `odom` | only when the session's Nav2 stage is enabled and the goal is inside the geofence |

Result, `std_msgs/String` JSON on `/gsn/autolab/primitive_result`:
`{"id", "ok", "reason", "turned_rad"|"walked_m", "seconds", "odom_start", "odom_end"}`.

Server-side guards: a runner heartbeat on `/gsn/autolab/heartbeat` (2 Hz,
JSON naming the session). If it is older than 1.5 s, the server cancels the
active primitive and releases the lease; heartbeats from any other session keep
nothing alive. Geofence: the runner publishes the session start pose on
`/gsn/autolab/geofence_origin` (reliable, transient local) at bringup and on
every resume. Until an origin arrives, and after any odometry discontinuity
(jump over 0.3 m or 0.3 rad, frame change, stamps going back), the server
refuses translating requests. It refuses any request whose predicted end lies
more than `geofence_m` (default 2.5 m) from the origin. One request at a time; a second one while busy is rejected.
On e-stop, guardian fire, shield stop or lease loss, the active primitive ends
with `ok: false`, and the runner moves to `PAUSED_SAFETY`. It does not resume
motion until the stop clears, and it never clears an e-stop itself.

Implementation (`ros2_ws/src/go2_autolab`, 2026-12-07, desk-tested only):

- The server builds `Go2Robot` with MOSAIC's own `make_go2_robot` and a `Supervision` lease
  (wired as `mosaic_ros/system_runtime.py` does for the tool agent) and follows
  `SupervisedSkill`'s lease protocol. Turns are the plain closed-loop `cmd_rotate` turn
  (`turn_fallback` false: no step-out walk inside a turn).
- Geofence applies to `walk`, `backup` and `nav_goal`; `turn`, `stand`, `sit`, `hold` are in
  place. Origin only from the runner's origin topic (no implicit first-pose origin).
- The posture guard and lease beating during `start` mirror `mosaic_node` and `SupervisedSkill`:
  a fall or unsafe posture mid-primitive cancels it (`posture_unsafe`, e-stop latched).
- Motion mode is explicit: `run_lab.sh autonomous` runs `--motion live` (bridge `dry_run:=false`);
  bringup checks the bridge's reported `dry_run` and fails on a mismatch.
- The bridge starts with its e-stop latch set: the operator releases it once with L1 + Start.
  Nothing in this stack ever clears it.
- Rejections answer on the result topic with `ok: false`, `reason: "rejected: ..."`. Results
  also carry `kind`, `safety` (the stop that ended it, or null) and `mosaic` (the raw
  `Go2Robot` result). A walk that Go2Robot ends at its own obstacle clearance keeps MOSAIC's
  `ok: true` (`reason: obstacle_clearance`, `walked_m` short); shield, e-stop, guardian and
  lease stops are always `ok: false`.
- Status JSON at 2 Hz on `/gsn/autolab/primitive_status` (busy, active id, `motion_block`,
  last safety stop, geofence, heartbeat age, odom). The runner enters and leaves
  `PAUSED_SAFETY` from `motion_block`.
- `nav_goal` is validated and geofenced but has no qualified Nav2 path yet (Go2Navigator needs
  MOSAIC's Nav2 setup): with `enable_nav_goal` true it ends `ok: false` with a backend error.
- `autolab_safety.launch.py` also starts `mosaic_posture`: `Go2Robot` needs `/mosaic/posture`.

## Session stages

Each stage has preconditions, a budget (attempts, motions, wall time), an
acceptance check, and a checkpoint. A stage that fails its budget is recorded
as failed with its reason, and later stages that do not depend on it still
run.

| # | stage | needs | robot | output |
|---|---|---|---|---|
| 0 | preflight | | still | topics alive, sport service on, no lease holder, battery, disk, clock |
| 1 | bringup | 0 | still | camera node, LiDAR relay, depth node, safety layer, primitive_server |
| 2 | survey | 1 | turns in place | 8 headings x 4 s static segments; LiDAR free space; feature-richness score per heading |
| 3 | latency | 1 | turns in place | yaw segments from bounded turns; lag fitted on fit turns, checked on held-out turns |
| 4 | viewpoints | 2 | walks/turns | planned viewpoints (fit/heldout split written first), static segments at each, plus moving segments |
| 5 | calibrate | 3 (latency optional), 4 | still | targetless extrinsics, observability report; insufficient data loops back to 4 within budget |
| 6 | evaluate | 5 | still | held-out consistency, discrimination check, cross-method rotation agreement, comparison with the 2026-10 pole candidate (reference only) |
| 7 | clockab | 1 | still (holds) | registered NVDEC/VIC A/B (`docs/preregistration/nvdec-clock-latency.md`), unchanged |
| 8 | mapping | 6 passed | walks within geofence | live semantic map with session-calibrated files; consistency metrics |
| 9 | grounding | 8 | still | language queries against the live map; grounding consistency |
| 10 | semantic nav | 9, Nav2 qualified | Nav2 goals in geofence | physical approach, self-verified arrival (consistency only) |

Stages 8 to 10 stay disabled until 6 has passed on the real robot.

## Data layout on the robot

```
~/gsn_lab/sessions/<UTC>/
  session.json      state machine checkpoint (stage, attempt, budgets used)
  ledger.jsonl      append-only: every plan, motion request/result, segment, fit, decision
  split.json        viewpoint -> fit | heldout, written before capture
  capture/<segment>/   capture_recorder format (scripts/calib/README.md)
  results/<stage>/     reports, overlays, fitted yaml (never written over the repo defaults)
```

## Resume

`session.json` is written atomically after every step. A restarted runner
reads it, re-runs preflight, republishes the session origin (never moved; if
odometry was reset or jumped, translations are refused for the rest of the
session, stages that need them fail with that reason, and it is logged), and continues the first unfinished step. A step that was
running when the runner died is repeated, not assumed done.
