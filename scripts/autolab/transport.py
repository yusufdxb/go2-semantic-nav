"""Transport between the runner and the robot: an interface plus the ROS 2 implementation.

The runner only uses `Transport`. `RosTransport` talks to the real topics; tests and the desk
rehearsal use `fakes.FakeTransport` (file-backed world, no ROS). The runner never publishes a
velocity: the only outputs are the primitive request and the heartbeat.

Topics (docs/autonomous_lab.md "Motion interface"):
  /gsn/autolab/primitive_request   std_msgs/String JSON   (runner -> primitive_server)
  /gsn/autolab/primitive_result    std_msgs/String JSON   (primitive_server -> runner)
  /gsn/autolab/heartbeat           std_msgs/String JSON, 2 Hz (runner -> primitive_server)
Read only:
  /odom (MOSAIC relay), /mosaic/guardian/status, /mosaic/go2/bridge_status, /lowstate (bms_state.soc,
  motor_state[].temperature; field names as used by mosaic-go2 scripts/lab_demo/ros_checks.py).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import threading
import time

REQUEST_TOPIC = "/gsn/autolab/primitive_request"
RESULT_TOPIC = "/gsn/autolab/primitive_result"
HEARTBEAT_TOPIC = "/gsn/autolab/heartbeat"
HEARTBEAT_HZ = 2.0
STATUS_TOPIC = "/gsn/autolab/primitive_status"        # busy, active_id, bridge estop/rearm/latch (server)
ORIGIN_TOPIC = "/gsn/autolab/geofence_origin"         # {"v":1,"session","x","y","yaw"}, reliable + transient_local
GUARDIAN_TOPIC = "/mosaic/guardian/status"
BRIDGE_TOPIC = "/mosaic/go2/bridge_status"


class Transport:
    """What the runner needs from the robot. All methods are non-blocking or bounded."""

    def pose(self) -> tuple[float, float, float] | None:             # base (x, y, yaw) in odom
        raise NotImplementedError

    def topic_rates(self, topics: list[str], seconds: float) -> dict[str, float]:
        raise NotImplementedError

    def publisher_count(self, topic: str) -> int:
        raise NotImplementedError

    def tf_ok(self, parent: str, child: str) -> bool | None:
        raise NotImplementedError

    def guardian(self) -> dict | None:
        raise NotImplementedError

    def bridge(self) -> dict | None:
        raise NotImplementedError

    def lowstate(self) -> dict:       # {"soc": float|None, "motor_max_c": float|None, "available": bool}
        raise NotImplementedError

    def send(self, req: dict) -> None:
        raise NotImplementedError

    def primitive_status(self) -> dict | None:   # latest /gsn/autolab/primitive_status, None if absent/stale
        raise NotImplementedError

    def publish_origin(self, msg: dict) -> None:
        raise NotImplementedError

    def result(self, req_id: str) -> dict | None:
        raise NotImplementedError

    def start_heartbeat(self, alive, session: str) -> None:
        raise NotImplementedError

    def stop_heartbeat(self) -> None:
        raise NotImplementedError

    def close(self) -> None:
        pass


class SystemProbe:
    """Host checks that are not ROS: processes, disk, clock."""

    def cmdlines(self) -> list[str]:
        out = []
        me = os.getpid()
        for d in os.listdir("/proc"):
            if not d.isdigit() or int(d) == me:
                continue
            try:
                with open(f"/proc/{d}/cmdline", "rb") as f:
                    out.append(f.read().replace(b"\0", b" ").decode(errors="replace").strip())
            except OSError:
                continue
        return [c for c in out if c]

    def procs(self) -> list[tuple[int, int, str]]:
        """(pid, process group id, cmdline) for every readable process except this one."""
        out = []
        for d in os.listdir("/proc"):
            if not d.isdigit() or int(d) == os.getpid():
                continue
            try:
                with open(f"/proc/{d}/cmdline", "rb") as f:
                    cmd = f.read().replace(b"\0", b" ").decode(errors="replace").strip()
                if cmd:
                    out.append((int(d), os.getpgid(int(d)), cmd))
            except (OSError, ProcessLookupError):
                continue
        return out

    def pids_matching(self, needle: str) -> list[int]:
        out = []
        for d in os.listdir("/proc"):
            if not d.isdigit() or int(d) == os.getpid():
                continue
            try:
                with open(f"/proc/{d}/cmdline", "rb") as f:
                    if needle in f.read().replace(b"\0", b" ").decode(errors="replace"):
                        out.append(int(d))
            except OSError:
                continue
        return out

    def disk_free_gb(self, path: str) -> float:
        return shutil.disk_usage(path).free / 1e9

    def unix_time(self) -> float:
        return time.time()

    def pid_alive(self, pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return True
        except (OSError, ValueError):
            return False


class Heartbeat:
    """2 Hz heartbeat thread, gated on the main loop: if the runner's loop stops ticking for more than
    `max_gap` s (hung, deadlocked), the heartbeat stops too, and the server cancels and releases."""

    def __init__(self, publish, alive, session: str, max_gap: float = 1.0):
        self.publish, self.alive, self.session, self.max_gap = publish, alive, session, max_gap
        self.stop_ev = threading.Event()
        self.seq = 0
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        while True:
            if time.monotonic() - self.alive() <= self.max_gap:
                self.seq += 1
                self.publish(json.dumps({"v": 1, "session": self.session, "seq": self.seq, "t": time.time()}))
            if self.stop_ev.wait(1.0 / HEARTBEAT_HZ):
                return

    def stop(self):
        self.stop_ev.set()
        self.th.join(timeout=2)


def yaw_of(qz: float, qw: float, qx: float = 0.0, qy: float = 0.0) -> float:
    return math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


class RosTransport(Transport):
    def __init__(self, odom_topic: str = "/odom", lowstate_topic: str = "/lowstate"):
        import rclpy
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from std_msgs.msg import String
        from nav_msgs.msg import Odometry

        self._rclpy = rclpy
        self._String = String
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("gsn_autolab_runner")
        self.lock = threading.Lock()
        self._last: dict = {}
        self._results: dict = {}
        self._pose = None
        self._lowstate_available = False
        n = self.node
        self.req_pub = n.create_publisher(String, REQUEST_TOPIC, 10)
        self.hb_pub = n.create_publisher(String, HEARTBEAT_TOPIC, 10)
        n.create_subscription(String, RESULT_TOPIC, self._on_result, 10)
        n.create_subscription(String, GUARDIAN_TOPIC, lambda m: self._keep_json(GUARDIAN_TOPIC, m), 10)
        n.create_subscription(String, BRIDGE_TOPIC, lambda m: self._keep_json(BRIDGE_TOPIC, m), 10)
        n.create_subscription(String, STATUS_TOPIC, lambda m: self._keep_json(STATUS_TOPIC, m), 10)
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        self.origin_pub = n.create_publisher(String, ORIGIN_TOPIC, QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST, depth=1))
        n.create_subscription(Odometry, odom_topic, self._on_odom, qos_profile_sensor_data)
        try:   # unitree_go is in the robot's unitree_ros2 overlay; absent on a desktop
            from unitree_go.msg import LowState
            n.create_subscription(LowState, lowstate_topic, self._on_low, qos_profile_sensor_data)
            self._lowstate_available = True
        except ImportError:
            pass
        from tf2_ros import Buffer, TransformListener
        self.tf_buf = Buffer()
        self.tf_listener = TransformListener(self.tf_buf, n, spin_thread=False)
        self.exe = MultiThreadedExecutor(num_threads=3)
        self.exe.add_node(n)
        self.spin = threading.Thread(target=self._spin_forever, daemon=True)
        self.spin.start()
        self.hb: Heartbeat | None = None

    def _keep_json(self, topic, m):
        try:
            d = json.loads(m.data)
        except ValueError:
            return
        with self.lock:
            self._last[topic] = (time.monotonic(), d)

    def _on_result(self, m):
        try:
            d = json.loads(m.data)
        except ValueError:
            return
        with self.lock:
            self._results[str(d.get("id"))] = d

    def _on_odom(self, m):
        p, q = m.pose.pose.position, m.pose.pose.orientation
        with self.lock:
            self._pose = (time.monotonic(), (p.x, p.y, yaw_of(q.z, q.w, q.x, q.y)))

    def _on_low(self, m):
        soc = getattr(getattr(m, "bms_state", None), "soc", None)
        temps = [int(getattr(x, "temperature", 0)) for x in getattr(m, "motor_state", [])[:12]]
        with self.lock:
            self._last["/lowstate"] = (time.monotonic(), {"soc": None if soc is None else float(soc),
                                                          "motor_max_c": max(temps) if any(temps) else None})

    def _fresh(self, topic, max_age=2.0):
        with self.lock:
            v = self._last.get(topic)
        return v[1] if v and time.monotonic() - v[0] <= max_age else None

    def pose(self):
        with self.lock:
            v = self._pose
        return v[1] if v and time.monotonic() - v[0] <= 1.0 else None

    def _spin_forever(self):
        """The main executor, kept alive. One exception in a callback or a stale handle used to end
        exe.spin() silently, and from then on no result, status or odometry arrived (live sessions
        20261208T010332Z, 013058Z, 013820Z: InvalidHandle 'destruction was requested')."""
        import rclpy
        while rclpy.ok():
            try:
                self.exe.spin_once(timeout_sec=0.1)
            except Exception as e:   # noqa: BLE001 - log and keep the runner's subscriptions alive
                print(f"[transport] executor callback error (kept spinning): {type(e).__name__}: {e}", flush=True)

    def topic_rates(self, topics, seconds):
        """Message rates, measured on a separate short-lived node and executor spun in this thread, so no
        subscription is ever created or destroyed under the main executor (the race that killed its thread)."""
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rosidl_runtime_py.utilities import get_message
        from rclpy.qos import qos_profile_sensor_data
        types = dict(self.node.get_topic_names_and_types())
        counts = {t: 0 for t in topics}
        node = rclpy.create_node(f"autolab_rates_{os.getpid()}_{int(time.monotonic() * 1000) % 100000}")
        exe = SingleThreadedExecutor()
        exe.add_node(node)
        try:
            for t in topics:
                if t not in types:
                    continue
                cls = get_message(types[t][0])
                node.create_subscription(cls, t, lambda _m, t=t: counts.__setitem__(t, counts[t] + 1),
                                         qos_profile_sensor_data)
            t_end = time.monotonic() + seconds
            while time.monotonic() < t_end:
                exe.spin_once(timeout_sec=0.05)
        finally:
            exe.remove_node(node)
            node.destroy_node()
            exe.shutdown()
        return {t: counts[t] / seconds for t in topics}

    def publisher_count(self, topic):
        return self.node.count_publishers(topic)

    def tf_ok(self, parent, child):
        from rclpy.time import Time
        try:
            return bool(self.tf_buf.can_transform(parent, child, Time()))
        except Exception:  # noqa: BLE001 - tf2 raises several types; any of them means "not available"
            return False

    def guardian(self):
        return self._fresh(GUARDIAN_TOPIC)

    def bridge(self):
        return self._fresh(BRIDGE_TOPIC)

    def lowstate(self):
        v = self._fresh("/lowstate", 3.0) or {}
        return {"soc": v.get("soc"), "motor_max_c": v.get("motor_max_c"), "available": self._lowstate_available}

    def send(self, req):
        self.req_pub.publish(self._String(data=json.dumps(req)))

    def primitive_status(self):
        return self._fresh(STATUS_TOPIC, 2.0)

    def publish_origin(self, msg):
        self.origin_pub.publish(self._String(data=json.dumps(msg)))

    def result(self, req_id):
        with self.lock:
            return self._results.pop(req_id, None)

    def start_heartbeat(self, alive, session):
        self.hb = Heartbeat(lambda s: self.hb_pub.publish(self._String(data=s)), alive, session)

    def stop_heartbeat(self):
        if self.hb:
            self.hb.stop()
            self.hb = None

    def close(self):
        self.stop_heartbeat()
        self.exe.shutdown()
        self.node.destroy_node()
        self._rclpy.try_shutdown()
