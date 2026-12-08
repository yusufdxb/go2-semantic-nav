# Development notes: targetless calibration tools

**Development data, not evidence.** Nothing here supports or refutes C1 or C2 of
`docs/preregistration/targetless-calibration.md`. These numbers come from
synthetic sessions and from older captures assembled with
`scripts/calib/targetless/make_dev_session.py`. They show how the tools behave and
where the risks are. Recorded 2026-12-07 on branch `feat/autolab-calib`.

## Synthetic multi-view sessions (`synth_session.py`)

Ray-cast box rooms. Camera 640x360, fx 320. The true pose is the nominal pose
moved by (+1.5 cm, -1.0 cm, +2.0 cm, +1.5 deg roll, -2.0 deg pitch, +2.5 deg
yaw), which is about 3.6 deg from nominal. The simulated LiDAR's beam grid is
jittered for each cloud, so accumulated clouds behave like a non-repetitive
scan.

| session | fit / heldout | fit vs truth | observability (contrast / SE) | H1 min fraction | H2 median (nominal) | H3 max pairwise | status |
|---|---|---|---|---|---|---|---|
| 9 views, room | 6 / 3 | 0.34 deg, 0.56 cm | roll 2.6 (weak) | 0.962 | 0.80 px (11.9) | 0.53 deg | INSUFFICIENT (roll) |
| 18 views, room + horizontals, 4 clouds | 12 / 6 | 0.15 deg, 0.67 cm | all >= 6 | 1.000 | 0.87 px (12.2) | 0.49 deg | INSUFFICIENT (H3) |
| 18 views, same, 8 clouds | 12 / 6 | 0.20 deg, 0.82 cm | all >= 4 | 1.000 | 0.72 px (12.0) | 0.50 deg | INSUFFICIENT (H3) |
| 18 views, room, 8 clouds | 12 / 6 | 0.13 deg, 0.63 cm | z 3.0, pitch 2.6 (weak) | 1.000 | 0.47 px (11.9) | 0.27 deg | INSUFFICIENT (z, pitch) |

- The fit recovers the known 3.6 deg offset to 0.13 to 0.34 deg and under 1 cm.
  The six starts agree to within 0.12 deg.
- H3's bootstrap part is the binding bar. Five with-replacement bootstrap fits
  over 12 fit viewpoints spread 0.33 to 0.54 deg, mostly in pitch or yaw, against
  the 0.3 deg bar. That spread falls roughly as 1/sqrt(n), so passing likely needs
  about 25 to 35 fit viewpoints. The budget allows 3 rounds of at most 6 more
  viewpoints each.
- A scene with geometry but no image edges fails H1, as registered (test).
- A single pose looking only at tall poles gives INSUFFICIENT with pitch weak
  (test).
- Discontinuities: the first version compared each point with the farthest
  return in a 41 px window. That flagged whole surfaces seen at grazing angles,
  and the objective was not minimized at the truth. The tool now compares each
  point with the first return beyond its own splat along +-u and +-v.
- R1 on synthetic turns and walks: 0.42 deg from truth. With turns only, yaw is
  weak, as expected.

## Real captures (measured intrinsics 2026-10-15)

### 2026-10-15 static scenes (15 scenes, all from ONE robot pose)

`dev_scenes`: S0..S6, C1..C8 linked in that order and split by the registered
rule, giving 10 fit and 5 heldout. Wall time 99 s.

- About 450 to 1040 discontinuity points per scene at nominal.
- Observability: x 0.45/0.63, y 1.20/0.88 and yaw 2.43/1.43 are **unobservable**.
  z 7.3/2.0, roll 3.4/0.75 and pitch 7.6/1.4 are observable.
- The fit runs away along the unobservable directions: xyz (-0.04, +0.41,
  -0.05) m, yaw 3.1 deg off nominal. The starts disagree by 5 to 7 deg and 39 to
  64 cm. **INSUFFICIENT** (x, y, yaw), which is the correct refusal. One pose
  cannot separate yaw from a sideways shift.
- Held-out: H1 min fraction 0.045 (-y), so it fails. H2 median 3.59 px against
  15.9 px at nominal.
- Gap to the pole candidate (reference only): 7.2 deg and 56 cm, driven by the
  runaway translation. This is not a real disagreement.

### 2026-10-13 chair bag (driven by remote)

Converted read-only with `bag_to_capture.py`: 1121 frames, 1208 clouds and 11757
`/tf` odom poses over 78 s. Odometry shows three stationary stretches (P1 0 to
43 s, P2 51 to 58 s, P3 66 to 78 s), a 1.06 m walk with -8 deg yaw, and a 0.34 m
move. There are no clean turns in place.

- E1 (`dev_chair3`: P1 and P3 fit, P2 heldout). P2 is invalid because the base
  rotated 1.16 deg while settling (limit 1.0). The fit has 2 viewpoints and the
  nominal start is best (13.59). The perturbed starts end 2.2 to 3.3 deg away
  with scores within 3 to 15 %, so the optimum is ambiguous: **INSUFFICIENT**.
  Gap to the pole candidate: 3.8 deg, 12 cm.
- R1. Gait sway makes almost every frame pair a 4 to 6 deg rotation pair. The
  camera rotation angle (essential matrix) disagrees with the odometry angle by
  more than 1 deg on 10 of 13 pairs (base 4.1 to 6.1 deg, camera 2.3 to 7.3 deg).
  Only 3 pairs remain, and their Wahba residual is 29 deg. **INSUFFICIENT.**
  There are no walk pairs, because sway exceeds the 2 deg walk limit within the
  0.3 m baseline.

## Risks for the session

1. **E1 power on real GO2 data.** On the only multi-scene real data (one pose),
   E1 cannot see x, y or yaw. Translation drifts by tens of centimetres when
   unconstrained. The registered bars refuse this correctly. Whether diverse
   viewpoints fix it is unknown. On synthetic data they do for observability, but
   H3's 0.3 deg bootstrap bar needs about 2 to 3 times the viewpoints the first
   round plans.
2. **R1 under gait sway.** Odometry and camera rotation angles disagree by up to
   about 2.5 deg on walking pairs. The likely causes are stamp skew (latency) or
   odometry attitude quality. R1 probably needs the latency correction from stage
   3 (calibrate.py applies the fit lag when `results/latency/report.json` passed)
   and clean turn-in-place segments. Without them R1 reports INSUFFICIENT and E1
   runs with 5 starts, which is a recorded deviation from the 6 registered starts.
3. **L1 rate gate with bounded turns.** For a 0.6 rad turn lasting T s in a
   segment of L s, the pooled yaw-rate RMS reaches 0.2 rad/s only if T * L is at
   most about 13 s^2. Slow turns or padded segments fail L1 (test).
