"""jetson_lab.sh: down signals only pidfile groups that run from our folders, finds the active session's
pidfiles by default, and autoup refuses a missing/unknown motion mode."""
import os
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
JL = os.path.join(os.path.dirname(HERE), "lab", "jetson_lab.sh")


def alive(p):
    return p.poll() is None


def test_down_only_signals_our_groups_and_sees_active_session(tmp_path):
    lab = tmp_path / "lab"
    (lab / "bin").mkdir(parents=True)
    sess = lab / "sessions" / "S1"
    (sess / "pids").mkdir(parents=True)
    os.symlink(sess, lab / "sessions" / "active")
    ours_sh = lab / "bin" / "node.sh"
    ours_sh.write_text("#!/usr/bin/env bash\nsleep 60\n")
    ours = subprocess.Popen(["bash", str(ours_sh)], start_new_session=True)
    foreign = subprocess.Popen(["sleep", "60"], start_new_session=True)   # e.g. a pid reused after a reboot
    try:
        (sess / "pids" / "camera").write_text(str(ours.pid))
        (sess / "pids" / "relay").write_text(str(foreign.pid))
        env = dict(os.environ, GSN_LAB=str(lab), GSN_WS=str(tmp_path / "ws"))
        env.pop("GSN_RUN", None)
        out = subprocess.run(["bash", JL, "down"], env=env, capture_output=True, text=True, timeout=60).stdout
        time.sleep(0.5)
        assert not alive(ours), out
        assert alive(foreign) and "relay pid" in out and "not ours" in out
        assert not os.listdir(sess / "pids")
    finally:
        for p in (ours, foreign):
            p.kill()
            p.wait()


def test_autoup_requires_explicit_motion_mode(tmp_path):
    env = dict(os.environ, GSN_LAB=str(tmp_path), GSN_RUN=str(tmp_path / "run"))
    p = subprocess.run(["bash", JL, "autoup"], env=env, capture_output=True, text=True, timeout=30)
    assert p.returncode == 64 and "live or dry" in p.stdout
    src = open(JL).read()
    assert '"dry_run:=$dry"' in src and "live) dry=false" in src and "dry) dry=true" in src
