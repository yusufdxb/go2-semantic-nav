"""`run_lab.sh autonomous` control-side flow against a fake LabLink (commands run locally in a fake
robot-computer HOME), a fake rsync (remote paths mapped into that HOME) and the fake-transport runner.

Proves: LabLink-only path (doctor, exec, resolve), host-key mismatch stops before anything runs,
detached start, ledger follow, restart with --resume after the runner is killed, results pulled.
"""
import json
import os
import signal
import stat
import subprocess
import sys
import threading
import time

import fakes

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
RUN_LAB = os.path.join(REPO, "scripts", "lab", "run_lab.sh")


def _exe(path, text):
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)


def setup(tmp):
    from test_runner import cfg_dict
    orin = tmp / "orin_home"
    (orin / "gsn_lab" / "bin").mkdir(parents=True)
    fb = tmp / "fakebin"
    fb.mkdir()
    world = fakes.make_world(str(tmp / "world.json"), exec_s=0.05)
    script = tmp / "script.json"
    script.write_text("{}")
    cfg = tmp / "cfg.json"
    cfg.write_text(json.dumps(cfg_dict()))
    _exe(str(fb / "lablink"), f"""#!/usr/bin/env bash
echo "lablink $*" >> {tmp}/lablink_calls.log
case "$1" in
  doctor) echo '{{"fake": true}}'; exit ${{FAKE_DOCTOR_RC:-0}} ;;
  status) echo '{{"devices": [{{"id": "lab/Jetson", "identity": "'"${{FAKE_IDENTITY:-verified}}"'"}}]}}' ;;
  resolve) echo 127.0.0.1 ;;
  exec) shift; while [ "${{1#--}}" != "$1" ]; do shift 2; done; shift; HOME={orin} bash -c "$*" ;;
  *) exit 4 ;;
esac
""")
    real = subprocess.run(["bash", "-c", "command -v rsync"], capture_output=True, text=True).stdout.strip()
    _exe(str(fb / "rsync"), f"""#!/usr/bin/env bash
a=()
while [ $# -gt 0 ]; do
  case "$1" in
    -e) shift 2; continue ;;
    *@*:*) a+=("{orin}/${{1#*:}}") ;;
    *) a+=("$1") ;;
  esac
  shift
done
exec {real} "${{a[@]}}"
""")
    _exe(str(orin / "gsn_lab" / "bin" / "jetson_lab.sh"), f"""#!/usr/bin/env bash
[ "$1" = autolab ] || exit 64
shift
export FAKE_WORLD={world} FAKE_TOOL_SCRIPT={script}
exec {sys.executable} {HERE}/autolab_runner.py --root $HOME/gsn_lab/sessions --config {cfg} --transport fake --fake-world {world} "$@"
""")
    kh = tmp / "kh"
    kh.mkdir()
    (kh / "lab.Jetson.known_hosts").write_text("lablink.lab.Jetson ssh-ed25519 AAAAfake\n")
    env = dict(os.environ, PATH=f"{fb}:{os.environ['PATH']}", LOCAL_RUNS=str(tmp / "local"), LABLINK_KH_DIR=str(kh))
    return orin, env


def test_hostkey_mismatch_stops_before_anything(tmp_path):
    orin, env = setup(tmp_path)
    env["FAKE_DOCTOR_RC"] = "6"
    p = subprocess.run(["bash", RUN_LAB, "autonomous", "--no-deploy"], env=env, capture_output=True, text=True, timeout=60)
    assert p.returncode == 6 and "HOST-KEY MISMATCH" in p.stdout
    calls = (tmp_path / "lablink_calls.log").read_text().splitlines()
    assert calls == ["lablink doctor --json Jetson"]
    assert not (orin / "gsn_lab" / "sessions").exists()


def test_unverified_identity_stops_before_anything(tmp_path):
    orin, env = setup(tmp_path)
    env["FAKE_IDENTITY"] = "unverified"
    p = subprocess.run(["bash", RUN_LAB, "autonomous", "--no-deploy"], env=env, capture_output=True, text=True, timeout=60)
    assert p.returncode == 6 and "not verified" in p.stdout
    calls = (tmp_path / "lablink_calls.log").read_text().splitlines()
    assert calls == ["lablink doctor --json Jetson", "lablink status Jetson --json"]
    assert not (orin / "gsn_lab" / "sessions").exists()


def test_autonomous_follow_resume_after_kill_and_pull(tmp_path):
    orin, env = setup(tmp_path)
    sessions = orin / "gsn_lab" / "sessions"
    killed = {}

    def killer():
        t_end = time.time() + 90
        while time.time() < t_end:
            for led in sessions.glob("*/ledger.jsonl"):
                if '"step": "H4"' in led.read_text():
                    pid = int((led.parent / "runner.pid").read_text())
                    os.kill(pid, signal.SIGKILL)
                    killed["pid"] = pid
                    return
            time.sleep(0.02)
    th = threading.Thread(target=killer)
    th.start()
    p = subprocess.run(["bash", RUN_LAB, "autonomous", "--no-deploy", "--stages", "0-2"], env=env,
                       capture_output=True, text=True, timeout=240)
    th.join()
    assert p.returncode == 0, p.stdout[-3000:] + p.stderr[-2000:]
    assert killed, "runner was never killed"
    assert "restarting with --resume" in p.stdout
    assert "SESSION END" in p.stdout
    calls = (tmp_path / "lablink_calls.log").read_text()
    assert "lablink doctor --json Jetson" in calls and "lablink resolve Jetson" in calls
    pulled = list((tmp_path / "local" / "autolab").glob("2*/results/summary.json"))
    assert pulled, os.listdir(tmp_path / "local")
    summ = json.load(open(pulled[0]))
    assert [summ[str(n)]["status"] for n in range(3)] == ["passed"] * 3
    # raw frames stay on the robot computer
    assert not list((tmp_path / "local").rglob("*.jpg"))
