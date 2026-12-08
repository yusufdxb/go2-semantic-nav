#!/usr/bin/env bash
# Control-PC side of the RGB + LiDAR lab run (target: under 10 minutes at the robot).
#
#   run_lab.sh wheels                 BEFORE the session (needs internet): fetch aarch64 Python wheels
#   run_lab.sh clock                  set the robot-computer clock from this PC if it differs by > 2 s
#                                     (runs automatically before every other robot-side command)
#   run_lab.sh deploy                 set robot-computer clock, copy sources, prepare + build
#   run_lab.sh up [nvv4l2|avdec]      start relay + C++ camera + lidar_depth (nominal calibration)
#   run_lab.sh probe [seconds]        health + latency table
#   run_lab.sh checkerboard           <= 120 s, stops itself at 30 boards / 75 % coverage
#   run_lab.sh scene label:x:y ...    15 s, robot still, taped objects in base_link metres
#   run_lab.sh yaw                    30 s, operator yaws the robot slowly with the remote
#   run_lab.sh down                   stop everything `up` started
#   run_lab.sh calibrate              offline calibration ON the robot computer (no bulk copy)
#   run_lab.sh pull [--full]          copy results + logs here (--full: raw capture, use the cable)
#   run_lab.sh offline [run_dir]      offline calibration on this PC from a --full pull
#   run_lab.sh all label:x:y ...      every step above in order, with operator prompts
#
#   run_lab.sh mlwheels               BEFORE the session (needs internet): detector wheels + weights (~2 GB)
#   run_lab.sh mldeploy               copy them over, install privately, check CUDA torch
#   run_lab.sh slam [name]            2D scan + slam_toolbox mapping + 60 s map autosave (after up)
#   run_lab.sh semantic [dir]         detector + scene graph, JSON snapshots (after slam; grounding off)
#   run_lab.sh maps                   copy saved maps and scene graph snapshots here
#
#   run_lab.sh clockab [blocks]       NVDEC/VIC clock A/B, ~10 min after up, robot still; see
#                                     docs/preregistration/nvdec-clock-latency.md
#
#   run_lab.sh autonomous [--resume SESSION] [--stages LIST] [--dry-run] [--no-deploy]
#                                     autonomous session (docs/autonomous_lab.md): LabLink preflight, deploy,
#                                     start the runner detached on the robot computer, follow its ledger,
#                                     restart it with --resume if it died, pull results. LabLink only.
#
# Robot computer: the first answering address in JETSON_HOSTS (default the
# GO2 payload's cable address 192.168.123.18; add the lab wifi address), or
# JETSON_HOST to force one. BASE_STACK: checkout of the base navigation stack
# that provides go2_localization. Nothing here commands robot motion.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
PW=${JETSON_PW:-123}
BASE_STACK=${BASE_STACK:-}
LOCAL_RUNS=${LOCAL_RUNS:-$HOME/rgb_lidar_runs}
WHEELS=${WHEELS:-$LOCAL_RUNS/wheels}  # cp310 numpy/opencv-headless/pyyaml wheels for offline install
WHEEL_GLOB=${WHEEL_GLOB:-*aarch64*.whl}  # only the robot computer's architecture goes over the link
ML=${ML:-$LOCAL_RUNS/ml}  # detector wheels (wheels/) and weights (weights/) for the robot computer
JETSON_HOSTS=${JETSON_HOSTS:-192.168.123.18}
T0=$(date +%s)

host() {
  [ -n "${JETSON_HOST:-}" ] && { echo "$JETSON_HOST"; return; }
  for h in $JETSON_HOSTS; do
    ping -c1 -W1 "$h" >/dev/null 2>&1 && { echo "$h"; return; }
  done
  echo "no route to the robot computer (tried: $JETSON_HOSTS; set JETSON_HOSTS or JETSON_HOST)" >&2; exit 1
}
H=""
r() { sshpass -p "$PW" ssh -o StrictHostKeyChecking=accept-new "unitree@$H" "$@"; }
step() { printf '\n== [%3ss] %s\n' "$(( $(date +%s) - T0 ))" "$*"; }
lab() { r "bash ~/gsn_lab/bin/jetson_lab.sh $*"; }

deploy() {
  [ -d "$BASE_STACK/go2_localization" ] || { echo "set BASE_STACK to the base stack checkout (needs go2_localization)"; exit 64; }
  step "clock + copy"
  r "echo $PW | sudo -S -p '' date -u -s '$(date -u '+%Y-%m-%d %H:%M:%S')' >/dev/null && date -u"
  r "mkdir -p ~/gsn_ws/src ~/gsn_lab/bin"
  local RS="sshpass -p $PW rsync -az --delete -e ssh"
  $RS --exclude build --exclude __pycache__ "$REPO/ros2_ws/src/go2_front_camera_cpp" "$REPO/ros2_ws/src/go2_rgb_lidar" \
      "$REPO/ros2_ws/src/go2_semantic_msgs" "$REPO/ros2_ws/src/go2_open_vocab_detector" "$REPO/ros2_ws/src/go2_scene_graph" \
      "$REPO/ros2_ws/src/go2_language_grounding" "$REPO/ros2_ws/src/go2_semantic_bringup" "unitree@$H:gsn_ws/src/"
  $RS --exclude __pycache__ --exclude test "$BASE_STACK/go2_localization" "unitree@$H:gsn_ws/src/"
  $RS "$REPO/scripts/lab/jetson_lab.sh" "$REPO/scripts/lab/lab_probe.py" "$REPO/scripts/lab/capture_recorder.py" \
      "$REPO/scripts/lab/latency_window.py" "$REPO/scripts/lab/clockab_analyze.py" \
      "$REPO/scripts/lab/offline_calibrate.sh" "unitree@$H:gsn_lab/bin/"
  # Calibration tools keep their repo-relative layout (they import go2_rgb_lidar from it).
  r "mkdir -p ~/gsn_lab/repo/scripts ~/gsn_lab/repo/ros2_ws/src"
  $RS --exclude __pycache__ --exclude 'test_*' "$REPO/scripts/calib" "unitree@$H:gsn_lab/repo/scripts/"
  $RS --exclude __pycache__ --exclude test "$REPO/ros2_ws/src/go2_rgb_lidar" "unitree@$H:gsn_lab/repo/ros2_ws/src/"
  echo "base stack go2_localization from $BASE_STACK @ $(git -C "$BASE_STACK" rev-parse --short HEAD)"
  # The lab network has no internet: if numpy/cv2/yaml are missing there,
  # install pre-downloaded wheels into a private folder (only our processes use it).
  if ! lab pycheck; then
    step "python deps from wheels"
    ls "$WHEELS"/*.whl >/dev/null 2>&1 || { echo "no wheels in $WHEELS (see docs/lab_run.md)"; exit 1; }
    r "mkdir -p ~/gsn_lab/wheels"
    sshpass -p "$PW" rsync -az -e ssh --include "$WHEEL_GLOB" --exclude '*' "$WHEELS"/ "unitree@$H:gsn_lab/wheels/"
    lab pydeps
  fi
  step "prepare + build on the robot computer"
  lab prepare
}

pull() {  # default: calibration results, logs and capture metadata (KB); --full: raw capture too
  step "pull ${1:-results}"
  local dst="$LOCAL_RUNS/$(date -u +%Y%m%dT%H%M%SZ)"
  mkdir -p "$dst"
  local filt=()
  # The robot computer's 2.4 GHz wifi measured 0.2-1.4 Mbit/s: raw frames stay
  # there unless asked for (use the cable for --full).
  [ "${1:-}" = "--full" ] || filt=(--include '*/' --include '*.yaml' --include '*.txt' --include '*.csv' \
                                   --include '*.log' --include '*.json' --include '*.jsonl' --include 'overlay/*' --exclude 'frames/*' --exclude 'clouds/*')
  sshpass -p "$PW" rsync -az -e ssh "${filt[@]}" "unitree@$H:gsn_lab/runs/current/" "$dst/"
  ln -sfn "$dst" "$LOCAL_RUNS/latest"
  du -sh "$dst"
}

mlwheels() {  # detector stack for JetPack 6 / CUDA 12.6 / Python 3.10 (see docs/jetson_cookbook.md)
  local idx=https://pypi.jetson-ai-lab.io/jp6/cu126/+simple
  local w="$ML/wheels"
  mkdir -p "$w" "$ML/weights"
  python3 -m pip download -q --no-deps --only-binary=:all: --platform linux_aarch64 --python-version 310 \
    --implementation cp --index-url "$idx" torch==2.8.0 torchvision==0.23.0 -d "$w"
  python3 -m pip download -q --no-deps --only-binary=:all: --platform manylinux2014_aarch64 --python-version 310 \
    --index-url "$idx" nvidia-cusparselt-cu12==0.7.1 -d "$w"
  python3 -m pip download -q --no-deps --only-binary=:all: --platform manylinux2014_aarch64 --python-version 310 \
    open_clip_torch==3.3.0 timm==1.0.30 ftfy==6.3.1 wcwidth==0.9.1 -d "$w"
  python3 -m pip wheel -q --no-deps -w "$w" git+https://github.com/ultralytics/CLIP.git \
    git+https://github.com/ChaoningZhang/MobileSAM.git
  # Weights from this PC's caches (fill them with scripts/prefetch_models.py,
  # and run YOLO-World set_classes once for the CLIP ViT-B/32 text encoder).
  local hf=$HOME/.cache/huggingface/hub/models--laion--CLIP-ViT-B-16-laion2B-s34B-b88K
  local src
  for src in "$REPO/yolov8s-worldv2.pt" "$HOME/.cache/ultralytics/yolov8s-worldv2.pt"; do
    [ -f "$src" ] && { cp "$src" "$ML/weights/"; break; }
  done
  cp "$HOME/.cache/mobile_sam/mobile_sam.pt" "$HOME/.cache/clip/ViT-B-32.pt" "$ML/weights/"
  cp -rL "$hf" "$ML/weights/"
  ls "$ML/weights"; du -sh "$ML"
}

mldeploy() {
  step "detector wheels + weights to the robot computer (~2 GB, about 5 min on the lab wifi)"
  r "mkdir -p ~/gsn_lab/ml"
  sshpass -p "$PW" rsync -a --partial -e ssh "$ML/wheels" "$ML/weights" "unitree@$H:gsn_lab/ml/"
  step "install (private folder) + CUDA check"
  lab mlinstall
}

maps() {
  step "maps"
  mkdir -p "$LOCAL_RUNS/maps"
  sshpass -p "$PW" rsync -az -e ssh "unitree@$H:gsn_lab/maps/" "$LOCAL_RUNS/maps/"
  du -sh "$LOCAL_RUNS/maps"
}

offline() {  # on this PC, from a pulled run (pull --full first)
  bash "$REPO/scripts/lab/offline_calibrate.sh" "${1:-$LOCAL_RUNS/latest}" "$REPO/scripts/calib"
}

prompt() {  # message; waits for Enter when interactive, else gives 10 s
  echo; echo ">>> $*"
  if [ -t 0 ]; then read -r -p ">>> press Enter to start " _; else sleep 10; fi
}

wheels() {  # numpy/cv2/yaml for the robot computer's Python 3.10 (aarch64), installed only if missing there
  mkdir -p "$WHEELS"
  for plat in manylinux2014_aarch64 manylinux_2_17_aarch64; do
    python3 -m pip download -q --dest "$WHEELS" --only-binary=:all: --python-version 3.10 --implementation cp \
      --platform "$plat" "numpy==1.26.4" "opencv-python-headless==4.10.0.84" "pyyaml==6.0.2"
  done
  ls -la "$WHEELS"/*aarch64*.whl
}

clockab() {  # start the clock A/B on the robot computer, then follow its log (it keeps running if the wifi drops)
  local blocks=${1:-6} seen=0 log t_end
  step "clockab: NVDEC/VIC clock A/B, $blocks blocks (~$(( blocks * 100 / 60 + 1 )) min); robot still, static view"
  lab clockab "$blocks" "$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)" || return 1
  t_end=$(( $(date +%s) + blocks * 3 * 75 + 120 ))
  while [ "$(date +%s)" -lt "$t_end" ]; do
    sleep 15
    log=$(r "tail -n +$(( seen + 1 )) ~/gsn_lab/runs/current/logs/clockab.log" 2>/dev/null) \
      || { echo "(robot computer not answering, retrying)"; continue; }
    [ -n "$log" ] || continue
    printf '%s\n' "$log"
    seen=$(( seen + $(printf '%s\n' "$log" | wc -l) ))
    case "$log" in  # done: return the analysis exit code (0 SUPPORTED/NULL, 3 INVALID)
      *"clockab: done"*) return "$(printf '%s\n' "$log" | sed -n 's/^clockab: done (analysis exit \([0-9]*\).*/\1/p' | tail -1)" ;;
      *"clockab: FAIL"*) return 1 ;;
    esac
    r "test -f ~/gsn_lab/runs/current/pids/clockab" 2>/dev/null \
      || { echo "clockab ended without finishing (log above; the clocks were restored on exit)"; return 1; }
  done
  echo "clockab: no end marker in the expected time; check run_lab.sh status"
  return 1
}

clock() {  # the robot computer has no battery-backed RTC and no internet: it boots at 1970
  local drift
  drift=$(r "date -u +%s" | awk -v now="$(date -u +%s)" '{d=now-$1; print (d<0?-d:d)}')
  if [ "${drift:-999999}" -gt 2 ]; then
    r "echo $PW | sudo -S -p '' date -u -s '$(date -u '+%Y-%m-%d %H:%M:%S')' >/dev/null"
    echo "clock: was ${drift}s off, set to $(r 'date -u')"
  else
    echo "clock: ok (${drift}s drift)"
  fi
}


# ---------------------------------------------------------------- autonomous (LabLink only)
# Never raw ssh/sshpass or guessed addresses: `lablink exec orin` for commands, `lablink resolve orin`
# only to give rsync an address. LabLink exit 6 (host-key mismatch) is a security stop.
ORIN=${ORIN_DEVICE:-Jetson}  # the GO2's Orin is registered in LabLink as lab/Jetson
ORIN_USER=${ORIN_USER:-unitree}
# Forwarded to every jetson_lab.sh call on the Orin (lablink exec does not carry the local environment).
RENV=${GSN_MOSAIC_SETUP:+GSN_MOSAIC_SETUP=$GSN_MOSAIC_SETUP }
# Fallback transport, only when LabLink itself cannot reach the robot computer (red after `lablink discover`)
# but a jump route exists: GSN_SSH_CONFIG names an ssh config whose host GSN_SSH_HOST pins the robot computer's
# host key (StrictHostKeyChecking yes, the key LabLink pinned). The reason is printed and kept in the log.
GSN_SSH_CONFIG=${GSN_SSH_CONFIG:-}
GSN_SSH_HOST=${GSN_SSH_HOST:-}
# LabLink path: rsync over LabLink's pinned identity (HostKeyAlias + LabLink's known_hosts for the device,
# strict checking). ORIN_KEY (site.name) is set by lablink_preflight from `lablink status`.
LABLINK_KH_DIR=${LABLINK_KH_DIR:-$HOME/.local/state/lablink/remote}
ORIN_KEY=""
if [ -n "$GSN_SSH_CONFIG" ]; then
  lx() { timeout "${LX_TIMEOUT:-60}" ssh -F "$GSN_SSH_CONFIG" "$GSN_SSH_HOST" "$*"; }
  lab_rs() { rsync -az -e "ssh -F $GSN_SSH_CONFIG" "$@"; }
else
  lx() { lablink exec --timeout "${LX_TIMEOUT:-60}" "$ORIN" "$*"; }
  lab_rs() {
    local kh="$LABLINK_KH_DIR/$ORIN_KEY.known_hosts"
    [ -n "$ORIN_KEY" ] && [ -s "$kh" ] || { echo "no LabLink pinned known_hosts for '$ORIN_KEY' ($kh): stop"; exit 6; }
    rsync -az -e "ssh -o BatchMode=yes -o HostKeyAlias=lablink.$ORIN_KEY -o UserKnownHostsFile=$kh -o GlobalKnownHostsFile=/dev/null -o StrictHostKeyChecking=yes" "$@"
  }
fi
orin_dst() {  # rsync destination prefix for the robot computer
  if [ -n "$GSN_SSH_CONFIG" ]; then echo "$GSN_SSH_HOST"; return; fi
  local addr rc=0
  addr=$(lablink resolve "$ORIN") || rc=$?
  [ "$rc" = 0 ] && [ -n "$addr" ] || { echo "lablink resolve $ORIN failed (exit $rc)" >&2; return "${rc:-5}"; }
  echo "$ORIN_USER@$addr"
}

lablink_preflight() {
  command -v lablink >/dev/null || { echo "lablink not installed: stop (no raw ssh fallback in autonomous mode)"; exit 3; }
  local rc=0 out st
  out=$(lablink doctor --json "$ORIN" 2>&1) || rc=$?
  case $rc in
    0) echo "LabLink doctor: $ORIN green" ;;
    6) echo "LabLink: HOST-KEY MISMATCH for $ORIN. Security stop: not bypassing (no trust --replace, no raw ssh)."; exit 6 ;;
    3) echo "LabLink daemon down (exit 3): stop"; exit 3 ;;
    *) echo "LabLink doctor exit $rc ($ORIN not green): stop"; echo "$out" | tail -20; exit "$rc" ;;
  esac
  st=$(lablink status "$ORIN" --json 2>&1) || { echo "lablink status $ORIN failed: stop"; echo "$st" | tail -5; exit 5; }
  read -r ORIN_KEY ident <<<"$(printf '%s' "$st" | python3 -c 'import json,sys
d=json.load(sys.stdin)["devices"][0]; print(d["id"].replace("/", "."), d.get("identity"))')"
  [ "$ident" = verified ] || { echo "LabLink identity for $ORIN is '$ident', not verified: security stop"; exit 6; }
  echo "LabLink identity: $ORIN_KEY verified"
}

auto_clock() {  # the robot computer has no RTC and no internet
  local t drift
  t=$(lx "date -u +%s") || { echo "clock: cannot read the robot computer clock"; exit 1; }
  drift=$(( $(date -u +%s) - t )); drift=${drift#-}
  if [ "$drift" -gt 2 ]; then
    lx "echo $PW | sudo -S -p '' date -u -s '$(date -u '+%Y-%m-%d %H:%M:%S')' >/dev/null && date -u"
    echo "clock: was ${drift}s off, set"
  else
    echo "clock: ok (${drift}s drift)"
  fi
}

auto_deploy() {
  local dst
  dst=$(orin_dst) || { echo "no route to the robot computer: stop"; exit 5; }
  step "deploy (rsync over the LabLink-resolved address)"
  lx "mkdir -p ~/gsn_ws/src ~/gsn_lab/bin/autolab ~/gsn_lab/sessions ~/gsn_lab/repo/scripts ~/gsn_lab/repo/ros2_ws/src"
  local pkgs=() p
  for p in go2_front_camera_cpp go2_rgb_lidar go2_semantic_msgs go2_open_vocab_detector go2_scene_graph \
           go2_language_grounding go2_semantic_bringup go2_autolab; do
    [ -d "$REPO/ros2_ws/src/$p" ] && pkgs+=("$REPO/ros2_ws/src/$p")
  done
  [ -d "$REPO/ros2_ws/src/go2_autolab" ] || echo "WARN: no ros2_ws/src/go2_autolab here (motion worker's package): bringup will fail"
  lab_rs --delete --exclude build --exclude __pycache__ "${pkgs[@]}" "$dst:gsn_ws/src/"
  lab_rs "$REPO/scripts/lab/jetson_lab.sh" "$REPO/scripts/lab/lab_probe.py" "$REPO/scripts/lab/capture_recorder.py" \
      "$REPO/scripts/lab/latency_window.py" "$REPO/scripts/lab/clockab_analyze.py" \
      "$REPO/scripts/lab/offline_calibrate.sh" "$dst:gsn_lab/bin/"
  lab_rs --delete --exclude __pycache__ --exclude 'test_*' --exclude fake --exclude fakes.py --exclude conftest.py \
      "$REPO/scripts/autolab/" "$dst:gsn_lab/bin/autolab/"
  lab_rs --delete --exclude __pycache__ --exclude 'test_*' "$REPO/scripts/calib" "$dst:gsn_lab/repo/scripts/"
  lab_rs --delete --exclude __pycache__ --exclude test "$REPO/ros2_ws/src/go2_rgb_lidar" "$dst:gsn_lab/repo/ros2_ws/src/"
  step "prepare + build on the robot computer"
  LX_TIMEOUT=1800 lx "${RENV}GSN_EXTRA_PACKAGES=go2_autolab bash ~/gsn_lab/bin/jetson_lab.sh prepare"
}

auto_start() {  # session, runner args...: detached, survives the control link
  local sess=$1; shift
  lx "mkdir -p ~/gsn_lab/sessions && setsid nohup env ${RENV}bash ~/gsn_lab/bin/jetson_lab.sh autolab $* \
      >> ~/gsn_lab/sessions/$sess.runner.log 2>&1 < /dev/null & sleep 2; tail -3 ~/gsn_lab/sessions/$sess.runner.log"
}

auto_pull() {
  local sess=$1 addr dst="$LOCAL_RUNS/autolab/$1"
  addr=$(orin_dst) || { echo "pull: no route; results stay on the robot computer (~/gsn_lab/sessions/$sess)"; return 1; }
  mkdir -p "$dst"
  lab_rs --include '*/' --include '*.yaml' --include '*.txt' --include '*.csv' --include '*.log' --include '*.json' \
      --include '*.jsonl' --include '*.png' --exclude 'frames/*' --exclude 'clouds/*' --exclude '*.npy' --exclude '*.jpg' \
      "$addr:gsn_lab/sessions/$sess/" "$dst/"
  ln -sfn "$dst" "$LOCAL_RUNS/autolab/latest"
  du -sh "$dst"
}

auto_follow() {  # session: print the ledger as it grows; restart the runner with --resume if it died
  local sess=$1 dir="gsn_lab/sessions/$1" seen=0 restarts=0 out alive
  while true; do
    if ! out=$(lx "tail -n +$(( seen + 1 )) ~/$dir/ledger.jsonl 2>/dev/null"); then
      echo "(link down: the runner keeps going on the robot computer; retrying in 10 s)"; sleep 10; continue
    fi
    if [ -n "$out" ]; then
      printf '%s\n' "$out" | python3 "$REPO/scripts/autolab/ledger_view.py"
      seen=$(( seen + $(printf '%s\n' "$out" | wc -l) ))
    fi
    case "$out" in *'"kind": "session_end"'*) return 0 ;; *'"kind": "resume_refused"'*) return 3 ;; esac
    alive=$(lx "kill -0 \$(cat ~/$dir/runner.pid 2>/dev/null) 2>/dev/null && echo yes || echo no") || { sleep 10; continue; }
    if [ "$alive" = no ]; then
      out=$(lx "tail -n +$(( seen + 1 )) ~/$dir/ledger.jsonl 2>/dev/null") || continue
      [ -n "$out" ] && { printf '%s\n' "$out" | python3 "$REPO/scripts/autolab/ledger_view.py"; seen=$(( seen + $(printf '%s\n' "$out" | wc -l) )); }
      case "$out" in *'"kind": "session_end"'*) return 0 ;; *'"kind": "resume_refused"'*) return 3 ;; esac
      restarts=$(( restarts + 1 ))
      [ "$restarts" -le 3 ] || { echo "runner died $restarts times: stop (session $sess is resumable: run_lab.sh autonomous --resume $sess)"; return 1; }
      echo "runner not running and session not ended: restarting with --resume ($restarts/3)"
      auto_start "$sess" --resume "$sess" --commit "$COMMIT"
    fi
    sleep 5
  done
}

autonomous() {
  local resume="" stages="" dry="" deploy=1 sess rc=0
  while [ $# -gt 0 ]; do
    case $1 in
      --resume) resume=$2; shift 2 ;;
      --stages) stages=$2; shift 2 ;;
      --dry-run) dry=--dry-run; shift ;;
      --no-deploy) deploy=0; shift ;;
      *) echo "autonomous: unknown option $1"; exit 64 ;;
    esac
  done
  COMMIT=$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)
  if [ -n "$GSN_SSH_CONFIG" ]; then
    step "transport: ssh -F $GSN_SSH_CONFIG $GSN_SSH_HOST (LabLink fallback: ${GSN_FALLBACK_REASON:-not given})"
    lx "true" || { echo "fallback route does not answer: stop"; exit 5; }
  else
    step "LabLink preflight"; lablink_preflight
  fi
  step "clock"; auto_clock
  [ "$deploy" = 1 ] && [ -z "$resume" ] && auto_deploy
  if [ -n "$resume" ]; then
    sess=$resume
    step "resume session $sess"
    auto_start "$sess" --resume "$sess" --commit "$COMMIT"
  else
    sess=$(date -u +%Y%m%dT%H%M%SZ)
    # A new session never shares the robot computer with an earlier one: refuse while a runner lives,
    # otherwise stop a leftover stack (down signals only process groups it verifies as ours).
    if lx "pgrep -f '[a]utolab_runner.py' >/dev/null"; then
      echo "an autolab runner is still running on the robot computer: resume it (--resume) or let it end"; return 3
    fi
    step "stop any leftover autolab stack"; lx "${RENV}bash ~/gsn_lab/bin/jetson_lab.sh down" || true
    step "start session $sess"
    # --motion live: the bridge runs with dry_run:=false (the runner verifies what the bridge reports).
    # --dry-run is separate: preflight only, nothing started, no request sent.
    auto_start "$sess" --session "$sess" ${stages:+--stages "$stages"} $dry --motion live --commit "$COMMIT"
  fi
  auto_follow "$sess" || rc=$?
  step "pull results"; auto_pull "$sess" || true
  return "$rc"
}

cmd=${1:-}; shift || true
case "$cmd" in
  autonomous) autonomous "$@"; exit $? ;;
  offline) offline "$@"; exit 0 ;;
  wheels) wheels; exit 0 ;;
  mlwheels) mlwheels; exit 0 ;;
esac
H=$(host)
clock
case "$cmd" in
  clock) ;;
  deploy) deploy ;;
  up) step "up"; lab up "${1:-nvv4l2}" ;;
  probe) step "probe"; lab probe "${1:-15}" ;;
  checkerboard) step "checkerboard"; lab capture checkerboard 120 --image-rate 3 --no-clouds ;;
  scene)  # scene [NAME] label:x:y ... ; NAME (no colon) writes scene_NAME so placements do not overwrite each other
    step "scene"
    nm=()
    case "${1:-}" in ""|*:*) ;; *) nm=(--name "$1"); shift ;; esac
    lab capture scene 15 --image-rate 2 "${nm[@]}" --taped "$@" ;;
  yaw) step "yaw"; lab capture yaw 30 --no-clouds ;;
  down) step "down"; lab down ;;
  status) lab status ;;
  pull) pull "$@" ;;
  calibrate) step "calibrate on the robot computer"; lab calibrate ;;
  mldeploy) mldeploy ;;
  slam) step "slam"; lab slam "$@" ;;
  semantic) step "semantic"; lab semantic "$@" ;;
  maps) maps ;;
  clockab) clockab "$@" ;;
  all)
    [ $# -ge 1 ] || { echo "all: give the taped objects, e.g. chair:1.5:0 chair:3.0:0 chair:2.0:0.8"; exit 64; }
    deploy
    step "up"; lab up nvv4l2
    step "probe"
    if ! lab probe 15; then
      echo "probe reported FAILs (table above)"
      if [ -t 0 ]; then
        read -r -p ">>> continue anyway? [y/N] " ans
        [ "$ans" = y ] || { lab down; exit 2; }
      fi
    fi
    prompt "CHECKERBOARD: hold the board 0.5-1.5 m in front of the camera; sweep it over all four corners and the centre, tilt it. Stops itself when coverage is enough."
    step "checkerboard"; lab capture checkerboard 120 --image-rate 3 --no-clouds || true
    prompt "SCENE: robot still, board out of view, objects placed at: $*"
    step "scene"; lab capture scene 15 --image-rate 2 --taped "$@" || true
    prompt "YAW: robot standing, yaw it slowly left and right with the remote (about 0.5 rad/s) for 30 s."
    step "yaw"; lab capture yaw 30 --no-clouds || true
    step "down"; lab down
    step "calibrate on the robot computer"; lab calibrate || true
    pull
    step "done (robot time ends here; raw capture stays on the robot computer: run_lab.sh pull --full)"
    ;;
  *) sed -n '2,34p' "$0"; exit 64 ;;
esac
