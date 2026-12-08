"""Fake end-to-end rehearsal of the session runner (no ROS, no robot).

Fake world (fakes.py) + fake primitive server limits + fake recorder + fake calibrate/latency/clockab
tools with scripted exit codes. Each test runs a real Runner on a temporary session folder.
"""
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time

import pytest

import autolab_runner as R
import fakes
import planner as P

HERE = os.path.dirname(os.path.abspath(__file__))
FAKE = os.path.join(HERE, "fake")


def cfg_dict(**over):
    d = {"recorder": [sys.executable, os.path.join(FAKE, "fake_recorder.py")],
         "calibrate_cmd": [sys.executable, os.path.join(FAKE, "fake_tool.py"), "calibrate"],
         "latency_cmd": [sys.executable, os.path.join(FAKE, "fake_tool.py"), "latency"],
         "clockab_config_cmd": ["bash", os.path.join(FAKE, "fake_clockab.sh"), "config"],
         "clockab_cmd": ["bash", os.path.join(FAKE, "fake_clockab.sh"), "run"],
         "intrinsics": "/dev/null", "settle_s": 0.0, "poll_s": 0.005, "clear_hold_s": 0.3,
         "rate_window_s": 0.01, "commit": "test"}
    d.update(over)
    return d


@pytest.fixture
def env(tmp_path, monkeypatch):
    world = fakes.make_world(str(tmp_path / "world.json"))
    script = tmp_path / "script.json"
    script.write_text(json.dumps({}))
    monkeypatch.setenv("FAKE_WORLD", world)
    monkeypatch.setenv("FAKE_TOOL_SCRIPT", str(script))

    class E:
        pass
    e = E()
    e.tmp, e.world, e.script = tmp_path, world, script

    def runner(stages=None, dry=False, sid="S1", **over):
        r = R.Runner(str(tmp_path / "sessions" / sid), R.Config(**cfg_dict(**over)), fakes.FakeTransport(world),
                     fakes.FakeProbe(world))
        r.bringup = fakes.FakeBringup(r, world)
        r.new_session(sid, stages or list(range(0, 11)), dry)
        return r
    e.runner = runner
    return e


def ledger(r):
    with open(os.path.join(r.sdir, "ledger.jsonl")) as f:
        return [json.loads(x) for x in f]


def statuses(r):
    return {int(k): v["status"] for k, v in r.s["stages"].items()}


def check_heldout_never_fitted(r):
    inv = os.path.join(r.sdir, "results", "calibrate", "invocations.jsonl")
    sp = r.split()
    held = {v["static_segment"] for v in sp["viewpoints"] if v["split"] == "heldout"}
    calls = [json.loads(x) for x in open(inv)]
    assert calls
    for c in calls:
        assert not (set(c["fit"]) & held)
    # every viewpoint's split was in the ledger before any of its segments
    led = ledger(r)
    first_assign = {e["viewpoint"]: e["seq"] for e in led if e["kind"] == "split_assigned"}
    for e in led:
        if e["kind"] == "segment":
            vid = e["segment"].replace("scene_move_", "").replace("scene_", "")
            if vid.startswith("V"):
                assert first_assign[vid] < e["seq"], vid
    for v in sp["viewpoints"]:
        assert v["split"] == P.split_label(v["index"])


def check_requests_within_limits(world):
    for q in fakes.read(world)["requests"]:
        assert q["kind"] in ("turn", "walk", "stand", "sit", "hold", "backup")
        if q["kind"] == "turn":
            assert abs(q["args"]["rad"]) <= math.pi / 2
        if q["kind"] == "walk":
            assert 0.1 <= q["args"]["m"] <= 1.0


def test_happy_path(env):
    r = env.runner()
    assert r.run() == 0
    st = statuses(r)
    assert all(st[n] == "passed" for n in range(0, 8)), "; ".join(f"{k}={v['status']}:{v['reason'][:120]}" for k, v in sorted(r.s["stages"].items(), key=lambda kv: int(kv[0])) if k in "34567")
    assert all(st[n] == "skipped" for n in (8, 9, 10))
    assert "disabled" in r.stage(8)["reason"]
    check_heldout_never_fitted(r)
    check_requests_within_limits(env.world)
    reqs = fakes.read(env.world)["requests"]
    assert reqs and all(q["ok"] for q in reqs), [q for q in reqs if not q["ok"]]
    for i in range(1, 9):
        assert os.path.isdir(os.path.join(r.sdir, "capture", f"yaw_T{i:02d}"))
    sp = r.split()
    assert [t["split"] for t in sp["latency"]["sequences"][0]["turns"]] == ["fit", "heldout"] * 4
    assert sum(v["split"] == "heldout" and v["valid"] for v in sp["viewpoints"]) >= 3
    ev = json.load(open(os.path.join(r.sdir, "results", "evaluate", "report.json")))
    assert ev["absolute_accuracy"] == "not measurable without external ground truth"
    assert ledger(r)[-1]["kind"] == "session_end"
    s = json.load(open(os.path.join(r.sdir, "session.json")))
    assert s["state"] == "DONE"


def test_insufficient_replans_to_budget_then_fail_and_later_stages_run(env):
    env.script.write_text(json.dumps({"calibrate": [4, 4, 4, 4],
                                      "weak_axes": [["z", "pitch"], ["yaw"], ["roll"], ["z"]]}))
    r = env.runner()
    r.run()
    st = statuses(r)
    assert st[5] == "failed" and "insufficient data after 3" in r.stage(5)["reason"]
    assert st[6] == "skipped" and "prerequisite" in r.stage(6)["reason"]
    assert st[3] == "passed" and st[7] == "passed"
    sp = r.split()
    rounds = [v["round"] for v in sp["viewpoints"]]
    assert rounds.count(0) == P.INITIAL_VIEWPOINTS
    for k in (1, 2, 3):
        assert 1 <= rounds.count(k) <= P.MAX_VIEWS_PER_ROUND
    aims = {v["round"]: v["aim"] for v in sp["viewpoints"] if v["round"] > 0}
    assert aims == {1: "weak:z,pitch", 2: "weak:yaw", 3: "weak:roll"}
    check_heldout_never_fitted(r)
    assert len(open(os.path.join(r.sdir, "results", "calibrate", "invocations.jsonl")).readlines()) == 4


def test_calibration_fail_is_not_retried(env):
    env.script.write_text(json.dumps({"calibrate": [2]}))
    r = env.runner()
    r.run()
    assert statuses(r)[5] == "failed" and "no tuning retry" in r.stage(5)["reason"]
    assert len(open(os.path.join(r.sdir, "results", "calibrate", "invocations.jsonl")).readlines()) == 1
    assert statuses(r)[7] == "passed"


def test_latency_l1_fail_gets_another_sequence(env):
    env.script.write_text(json.dumps({"latency": [2, 0], "latency_gates": [{"L1": {"pass": False}, "L2": {"pass": True}}]}))
    r = env.runner(stages=[0, 1, 3])
    r.run()
    assert statuses(r)[3] == "passed"
    assert os.path.isdir(os.path.join(r.sdir, "capture", "yaw_T16"))
    assert r.split()["latency"]["active_sequence"] == 1


def test_latency_l2_fail_is_final(env):
    env.script.write_text(json.dumps({"latency": [2], "latency_gates": [{"L1": {"pass": True}, "L2": {"pass": False}}]}))
    r = env.runner(stages=[0, 1, 3])
    r.run()
    assert statuses(r)[3] == "failed" and "L2=False" in r.stage(3)["reason"]
    assert not os.path.isdir(os.path.join(r.sdir, "capture", "yaw_T09"))


def test_safety_pause_never_moves_until_cleared(env):
    fakes.make_world(env.world, estop_on=["s2-H3"])
    r = env.runner(stages=[0, 1, 2])
    cleared_at = {}

    def clear_later():
        while not fakes.read(env.world)["estop"]:
            time.sleep(0.01)
        time.sleep(1.0)
        n = len(fakes.read(env.world)["requests"])
        with fakes.world(env.world) as w:
            w["estop"] = False
        cleared_at["n"] = n
    th = threading.Thread(target=clear_later)
    th.start()
    r.run()
    th.join()
    assert statuses(r)[2] == "passed"
    led = ledger(r)
    i_pause = next(i for i, e in enumerate(led) if e["kind"] == "paused_safety")
    i_clear = next(i for i, e in enumerate(led) if e["kind"] == "safety_cleared")
    assert not [e for e in led[i_pause:i_clear] if e["kind"] == "motion_request"]
    reqs = fakes.read(env.world)["requests"]
    # nothing was sent while the e-stop was on; the first request after the clear is a stand
    assert reqs[cleared_at["n"]]["kind"] == "stand"
    assert [q for q in reqs[: cleared_at["n"]] if not q["ok"]][-1]["reason"].startswith("e-stop")
    assert any(e["kind"] == "step_repeat" and e["step"] == "H3" for e in led)


def test_safety_never_cleared_locks_motion_still_stages_run(env):
    fakes.make_world(env.world, estop_on=["s2-H1"])
    r = env.runner(pause_budget_s=0.5)
    r.run()
    st = statuses(r)
    assert st[2] == "failed" and "safety" in r.stage(2)["reason"]
    assert st[3] == "failed" and "locked" in r.stage(3)["reason"]
    assert st[4] == "skipped" and st[5] == "skipped"
    # clockab needs the robot sat before the safety layer stops: no sit while motion is locked, so no A/B
    assert st[7] == "failed" and "locked" in r.stage(7)["reason"]
    reqs = fakes.read(env.world)["requests"]
    i = next(k for k, q in enumerate(reqs) if not q["ok"])
    assert len(reqs) == i + 1     # not one request after the e-stop


def test_groot_active_refuses(env):
    fakes.make_world(env.world, procs=["/home/unitree/mosaic_ws/install/mosaic_ros/lib/mosaic_ros/mosaic_node --ros-args"])
    r = env.runner()
    r.run()
    st = statuses(r)
    assert st[0] == "failed" and "GROOT" in r.stage(0)["reason"]
    assert all(st[n] == "skipped" for n in range(1, 11))
    w = fakes.read(env.world)
    assert w["requests"] == [] and w["bringup_started"] == 0


def test_foreign_lease_holder_and_second_relay_refuse(env):
    fakes.make_world(env.world, guardian={"state": "BOUND", "bound_token": "abc"},
                     procs=["ros2 run go2_localization go2_state_relay_node"])
    r = env.runner()
    r.run()
    assert statuses(r)[0] == "failed"
    rep = {c["check"]: c["result"] for c in json.load(open(os.path.join(r.sdir, "results", "preflight", "report.json")))}
    assert rep["no lease holder"] == "FAIL" and rep["single relay"] == "FAIL"
    assert fakes.read(env.world)["requests"] == []


def test_unknown_battery_is_warn_and_low_battery_fails(env):
    fakes.make_world(env.world, lowstate_available=False)
    r = env.runner(stages=[0], sid="A")
    r.run()
    assert statuses(r)[0] == "passed"
    rep = {c["check"]: c["result"] for c in json.load(open(os.path.join(r.sdir, "results", "preflight", "report.json")))}
    assert rep["battery"] == "UNKNOWN"
    fakes.make_world(env.world, soc=12.0)
    r = env.runner(stages=[0], sid="B")
    r.run()
    assert statuses(r)[0] == "failed" and "battery" in r.stage(0)["reason"]


def test_dry_run_moves_nothing(env):
    r = env.runner(dry=True)
    r.run()
    st = statuses(r)
    assert st[0] == "passed" and all(st[n] == "skipped" for n in range(1, 11))
    assert "dry-run" in r.stage(4)["reason"]
    w = fakes.read(env.world)
    assert w["requests"] == [] and w["bringup_started"] == 0


def test_invalid_segment_retried_within_budget(env):
    fakes.make_world(env.world, rec_fail_once=["scene_survey_H2"])
    r = env.runner(stages=[0, 1, 2])
    r.run()
    assert statuses(r)[2] == "passed"
    segs = [e for e in ledger(r) if e["kind"] == "segment" and e["segment"] == "scene_survey_H2"]
    assert [s["ok"] for s in segs] == [False, True]
    assert os.path.isdir(os.path.join(r.sdir, "capture", "scene_survey_H2.attempt1"))


def test_split_assignment_can_never_change(env):
    r = env.runner(stages=[0])
    vp = P.Viewpoint(id="V02", index=2, split="heldout", round=0, x=0, y=0, yaw=0)
    r.add_viewpoints([vp])
    sp = r.split()
    sp["viewpoints"][0]["split"] = "fit"
    with pytest.raises(RuntimeError):
        r.write_split(sp)


def _spawn(tmp, world, script, args):
    cfgp = tmp / "cfg.json"
    cfgp.write_text(json.dumps(cfg_dict()))
    env = dict(os.environ, FAKE_WORLD=world, FAKE_TOOL_SCRIPT=str(script))
    return subprocess.Popen([sys.executable, os.path.join(HERE, "autolab_runner.py"), "--root", str(tmp / "sessions"),
                             "--config", str(cfgp), "--transport", "fake", "--fake-world", world] + args,
                            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def test_kill9_mid_stage_then_resume_repeats_the_step(env):
    fakes.make_world(env.world, exec_s=0.15)
    p = _spawn(env.tmp, env.world, env.script, ["--session", "K1", "--stages", "0-2"])
    led = env.tmp / "sessions" / "K1" / "ledger.jsonl"
    t_end = time.time() + 60
    killed_step = None
    while time.time() < t_end and p.poll() is None:
        if led.exists():
            lines = [json.loads(x) for x in led.read_text().splitlines()]
            done = {e["step"] for e in lines if e["kind"] == "step_done" and e.get("stage") == 2}
            if "H2" in done and any(e["kind"] == "motion_request" and e["step"] == "H3" for e in lines):
                os.kill(p.pid, signal.SIGKILL)
                p.wait()
                killed_step = "H3"
                break
        time.sleep(0.005)
    assert killed_step, p.stdout.read().decode()[-2000:]
    s = json.load(open(env.tmp / "sessions" / "K1" / "session.json"))
    assert s["stages"]["2"]["running_step"] == "H3" and "H3" not in s["stages"]["2"]["steps"]
    p2 = _spawn(env.tmp, env.world, env.script, ["--resume", "K1"])
    out = p2.communicate(timeout=120)[0].decode()
    assert p2.returncode == 0, out[-2000:]
    lines = [json.loads(x) for x in led.read_text().splitlines()]
    assert any(e["kind"] == "step_repeat" and e["step"] == "H3" for e in lines)
    assert any(e["kind"] == "origin_kept" for e in lines)
    s = json.load(open(env.tmp / "sessions" / "K1" / "session.json"))
    assert s["stages"]["2"]["status"] == "passed" and s["state"] == "DONE"
    # absolute-heading steps: after the repeat the robot still ends at the survey start heading
    pose = fakes.read(env.world)["pose"]
    origin = s["origin"]
    assert abs(P.wrap(pose[2] - origin[2])) < 0.05
    # no H0..H2 capture was redone
    for k in range(3):
        assert not (env.tmp / "sessions" / "K1" / "capture" / f"scene_survey_H{k}.attempt1").exists()


def test_resume_refused_when_groot_appeared(env):
    p = _spawn(env.tmp, env.world, env.script, ["--session", "G1", "--stages", "0-1"])
    assert p.wait(timeout=60) == 0
    with fakes.world(env.world) as w:
        w["procs"] = ["mosaic_bt_runner"]
    p2 = _spawn(env.tmp, env.world, env.script, ["--resume", "G1"])
    assert p2.wait(timeout=60) == 3
    lines = [json.loads(x) for x in (env.tmp / "sessions" / "G1" / "ledger.jsonl").read_text().splitlines()]
    assert lines[-1]["kind"] == "resume_refused"


def test_heartbeat_stops_when_main_loop_hangs():
    from transport import Heartbeat
    beats = []
    alive = {"t": time.monotonic()}
    hb = Heartbeat(lambda s: beats.append(time.monotonic()), lambda: alive["t"], "x")
    t_end = time.monotonic() + 1.2
    while time.monotonic() < t_end:   # main loop ticking
        alive["t"] = time.monotonic()
        time.sleep(0.02)
    assert len(beats) >= 2  # 2 Hz while the loop ticks (first beat immediately)
    hang = alive["t"]
    time.sleep(2.5)         # loop "hangs": alive stops updating
    hb.stop()
    assert max(beats) <= hang + 1.0 + 0.05   # no beat once the loop is more than max_gap (1 s) silent


def test_parse_stages():
    assert R.parse_stages("0-2,5") == [0, 1, 2, 5]
    assert R.parse_stages(None) == list(range(8))
    with pytest.raises(ValueError):
        R.parse_stages("11")


# ---------------------------------------------------------------- review fixes (B to E)

def test_motion_mode_verified_from_the_bridge(env):
    r = env.runner(stages=[0, 1], sid="D")
    r.run()
    mm = [e for e in ledger(r) if e["kind"] == "motion_mode"]
    assert statuses(r)[1] == "passed" and mm[-1]["intended"] == "dry" and mm[-1]["observed_bridge_dry_run"] is True
    r = env.runner(stages=[0, 1], sid="L", motion="live")
    r.run()
    mm = [e for e in ledger(r) if e["kind"] == "motion_mode"]
    assert statuses(r)[1] == "passed" and mm[-1]["observed_bridge_dry_run"] is False
    with fakes.world(env.world) as w:      # bridge ignores the requested mode: bringup must fail, not move
        w["force_bridge_dry_run"] = True
    r = env.runner(stages=[0, 1, 2], sid="M", motion="live")
    r.run()
    mm = [e for e in ledger(r) if e["kind"] == "motion_mode"]
    assert mm[-1]["observed_bridge_dry_run"] is True       # what the bridge reported, not the intent
    assert statuses(r)[1] == "failed" and "dry_run=True" in r.stage(1)["reason"]
    assert not [q for q in fakes.read(env.world)["requests"] if q["id"].startswith("s2")]


def test_mosaic_relay_named_like_go2_localization_is_not_a_second_relay(env):
    fakes.make_world(env.world, procs=[
        "/home/unitree/mosaic_ws/install/mosaic_go2_state/lib/mosaic_go2_state/mosaic_go2_state_relay "
        "--ros-args -r __node:=go2_state_relay_node"])
    r = env.runner(stages=[0], sid="R1")
    r.run()
    assert statuses(r)[0] == "passed"
    fakes.make_world(env.world, procs=[
        "/home/unitree/gsn_ws/install/go2_localization/lib/go2_localization/go2_state_relay_node --ros-args"])
    r = env.runner(stages=[0], sid="R2")
    r.run()
    assert statuses(r)[0] == "failed" and "single relay" in r.stage(0)["reason"]


def test_processes_in_our_pidfiles_are_ours(env, tmp_path):
    from transport import SystemProbe
    p = subprocess.Popen(["bash", "-c", 'exec -a "x/go2_localization/relay" sleep 30'], start_new_session=True)
    try:
        time.sleep(0.3)
        r = env.runner(stages=[0], sid="P1")
        r.probe = SystemProbe()
        rep = {c["check"]: c["result"] for c in r.preflight_checks()}
        assert rep["single relay"] == "FAIL"
        with open(os.path.join(r.sdir, "pids", "relay"), "w") as f:
            f.write(str(p.pid))
        rep = {c["check"]: c["result"] for c in r.preflight_checks()}
        assert rep["single relay"] == "PASS"
    finally:
        p.kill()
        p.wait()


def test_geofence_origin_published_and_kept_after_odom_jump(env):
    fakes.make_world(env.world, jump_after={"s2-H3": [0.5, 0.0, 0.0]})
    r = env.runner()
    r.run()
    w = fakes.read(env.world)
    o = r.s["origin"]
    assert w["geofence_origin"] == {"v": 1, "session": "S1", "x": o[0], "y": o[1], "yaw": o[2]}
    assert o == pytest.approx(list(fakes.DEFAULT_WORLD["pose"]))      # origin never moved
    st = statuses(r)
    assert st[2] == "passed" and st[3] == "passed" and st[7] == "passed"
    assert st[4] == "failed" and "translation refused" in r.stage(4)["reason"]
    assert st[5] == "skipped"
    led = ledger(r)
    i_jump = next(i for i, e in enumerate(led) if e["kind"] == "odom_jump")
    assert not [e for e in led[i_jump:] if e["kind"] == "motion_request" and e["req"]["kind"] in ("walk", "backup")]


def test_server_discontinuity_locks_translations_and_survives_resume(env):
    fakes.make_world(env.world)
    with fakes.world(env.world) as w:
        w["server_discontinuity"] = "odom jumped 0.80 m during walk"
    r = env.runner()
    r.run()
    assert r.s["translation_locked"] and "server odometry discontinuity" in r.s["translation_locked"]
    st = statuses(r)
    assert st[4] == "failed" and "translation refused" in r.stage(4)["reason"]
    reqs = fakes.read(env.world)["requests"]
    assert not [q for q in reqs if q["kind"] in ("walk", "backup")]
    assert any(e["kind"] == "odom_jump" and e.get("source") == "primitive_server" for e in ledger(r))


def test_no_result_waits_for_server_idle_before_anything(env):
    fakes.make_world(env.world, drop_result_on=["s2-H2"], drop_busy_s=1.0)
    r = env.runner(stages=[0, 1, 2], result_cancel_s=0.1, result_release_s=0.1, result_margin_s=0.1)
    r.run()
    assert statuses(r)[2] == "passed"
    kinds = [e["kind"] for e in ledger(r)]
    assert "no_result" in kinds and "server_busy_wait" in kinds and "paused_safety" in kinds
    reqs = fakes.read(env.world)["requests"]
    assert not [q for q in reqs if q["sent_while_busy"]]


def test_safety_clear_requires_rearm_and_latch_false(env):
    r = env.runner(stages=[0])
    assert r.safety_clear()
    for k in ("rearm_required", "estop_latched"):
        with fakes.world(env.world) as w:
            w[k] = True
        assert not r.safety_clear()
        with fakes.world(env.world) as w:
            w[k] = False
    assert r.safety_clear()


def test_motion_budget_derived_from_planned_legs(env):
    r = env.runner(stages=[0, 1, 2, 4])
    r.run()
    assert statuses(r)[4] == "passed"
    mb = [e for e in ledger(r) if e["kind"] == "motion_budget" and e["stage"] == 4]
    assert mb and mb[0]["viewpoints"] == P.INITIAL_VIEWPOINTS
    assert mb[0]["budget"] == min(R.MOTION_CEILING[4], math.ceil(R.LEG_FACTOR * mb[0]["planned_legs"])
                                  + R.PER_VIEW_EXTRA * P.INITIAL_VIEWPOINTS)
    assert r.stage(4)["motions"] <= r.stage(4)["motion_budget"] <= R.MOTION_CEILING[4]


# ---------------------------------------------------------------- adapt to the start (owner, 2026-12-08)
def test_no_viewpoints_relocates_resurveys_and_replans(env, monkeypatch):
    real = P.plan_viewpoints

    def plan(*a, **k):
        return [] if k.get("area", 0) == 0 else real(*a, **k)
    monkeypatch.setattr(P, "plan_viewpoints", plan)
    r = env.runner(stages=[0, 1, 2, 4])
    r.run()
    assert statuses(r)[4] == "passed", r.stage(4)["reason"]
    assert "after 1 relocations" in r.stage(4)["reason"]
    L = ledger(r)
    rel = [e for e in L if e["kind"] == "origin_relocated"]
    assert len(rel) == 1 and rel[0]["area"] == 1
    assert any(e["kind"] == "recovery" and e["area"] == 0 for e in L)
    # resurvey at the new area, its own survey copy kept, and every viewpoint planned there
    assert os.path.exists(os.path.join(r.sdir, "results", "survey", "survey_A1_.json"))
    assert {v["area"] for v in r.split()["viewpoints"]} == {1}
    w = fakes.read(env.world)
    assert w["geofence_origin"] is not None and w["origin_publishes"] >= 2
    assert all(q["ok"] for q in w["requests"])


def test_boxed_in_fails_cleanly_without_walking(env, monkeypatch):
    monkeypatch.setattr(P, "plan_viewpoints", lambda *a, **k: [])
    monkeypatch.setattr(P, "relocation_target", lambda *a, **k: None)
    r = env.runner(stages=[0, 1, 2, 4])
    r.run()
    assert statuses(r)[4] == "failed"
    assert "no reachable alternative observation area" in r.stage(4)["reason"]
    w = fakes.read(env.world)
    assert not [q for q in w["requests"] if q["id"].startswith("s4-") and q["kind"] == "walk"]


def test_relocations_are_bounded(env, monkeypatch):
    monkeypatch.setattr(P, "plan_viewpoints", lambda *a, **k: [])
    r = env.runner(stages=[0, 1, 2, 4])
    r.run()
    assert statuses(r)[4] == "failed"
    assert len([e for e in ledger(r) if e["kind"] == "origin_relocated"]) <= R.MAX_RELOCATIONS


def test_blocked_survey_turn_escapes_and_survey_passes(env):
    reason = ("blocked: obstacle_turn_clearance: a scan return 0.42 m from the robot centre (a turn of 50 deg sweeps "
              "it), a turn could hit it [nearest x=-0.25 y=-0.33 bearing=-128 deg side=right]")
    with fakes.world(env.world) as w:
        w["block_turn_on"] = {"-H3-": reason}
    r = env.runner(stages=[0, 1, 2])
    r.run()
    assert statuses(r)[2] == "passed", r.stage(2)["reason"]
    L = ledger(r)
    esc = [e for e in L if e["kind"] == "survey_escape"]
    assert len(esc) == 1 and esc[0]["move"] == "walk"     # return behind the robot: step forward, away from it
    assert r.stage(2)["steps"]["H3"]["valid"]
