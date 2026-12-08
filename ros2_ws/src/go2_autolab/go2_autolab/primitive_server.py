"""primitive_server: the autonomous lab runner's only motion path (docs/autonomous_lab.md).

Topics (std_msgs/String JSON unless noted):
  in   /gsn/autolab/primitive_request   one bounded request
  in   /gsn/autolab/heartbeat           runner heartbeat {"session": str, ...} (2 Hz); only the
                                        bound session's heartbeats count
  in   /gsn/autolab/geofence_origin     {"v":1,"session","x","y","yaw"} (reliable, transient
                                        local): sets the geofence origin, binds the session,
                                        clears an odometry discontinuity
  in   /odom                            nav_msgs/Odometry (state relay), geofence and odom_start/end
  out  /gsn/autolab/primitive_result    one result per request (rejections included)
  out  /gsn/autolab/primitive_status    2 Hz: busy, phase, active id, safety block, bridge flags,
                                        geofence, session, heartbeat age

Motion goes only through the backend (MosaicBackend: installed MOSAIC Go2Robot + lease).
"""

from __future__ import annotations

import json
import math
import signal
import threading
import time
from typing import Optional

import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy,
                       qos_profile_sensor_data)
from std_msgs.msg import String

from .primitive_logic import (CANCEL_CONFIRM_S, GEOFENCE_M_DEFAULT, HEARTBEAT_TIMEOUT_S,
                              Geofence, Heartbeat, OdomWatch, Runner, heartbeat_session,
                              parse_origin)

REQUEST_TOPIC = '/gsn/autolab/primitive_request'
RESULT_TOPIC = '/gsn/autolab/primitive_result'
STATUS_TOPIC = '/gsn/autolab/primitive_status'
HEARTBEAT_TOPIC = '/gsn/autolab/heartbeat'
ORIGIN_TOPIC = '/gsn/autolab/geofence_origin'
ORIGIN_QOS = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                        durability=DurabilityPolicy.TRANSIENT_LOCAL,
                        history=HistoryPolicy.KEEP_LAST, depth=1)
RELEASE_MAX_S = 6.0          # release_when_settled: up to POSTURE_CANCEL_CONFIRM_S
STOP_MARGIN_S = 3.0
ODOM_TOPIC = '/odom'
ODOM_FRESH_S = 0.5


def _yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class PrimitiveServer(Node):
    def __init__(self, backend_factory=None, **kw) -> None:
        super().__init__('autolab_primitive_server', **kw)
        self.declare_parameter('geofence_m', GEOFENCE_M_DEFAULT)
        self.declare_parameter('heartbeat_timeout_s', HEARTBEAT_TIMEOUT_S)
        self.declare_parameter('enable_nav_goal', False)
        self.declare_parameter('expect_dry_run', 'any')     # any | true | false (bridge_status)
        self.declare_parameter('turn_fallback', False)
        p = lambda n: self.get_parameter(n).value  # noqa: E731
        self._odom: Optional[tuple] = None
        self._odom_t: Optional[float] = None
        self._odom_lock = threading.Lock()
        self._odom_watch = OdomWatch()
        if backend_factory is None:
            from .mosaic_backend import MosaicBackend
            backend = MosaicBackend(self, expect_dry_run=p('expect_dry_run'),
                                    turn_fallback=bool(p('turn_fallback')))
        else:
            backend = backend_factory(self)
        self.backend = backend
        self.runner = Runner(
            backend=backend, odom_pose=self.odom_pose,
            geofence=Geofence(float(p('geofence_m'))),
            heartbeat=Heartbeat(float(p('heartbeat_timeout_s'))),
            nav_goal_enabled=bool(p('enable_nav_goal')))
        self._result_pub = self.create_publisher(String, RESULT_TOPIC, 10)
        self._status_pub = self.create_publisher(String, STATUS_TOPIC, 10)
        self.create_subscription(String, REQUEST_TOPIC, self._on_request, 10)
        self.create_subscription(String, HEARTBEAT_TOPIC, self._on_heartbeat, 10)
        self.create_subscription(String, ORIGIN_TOPIC, self._on_origin, ORIGIN_QOS)
        self.create_subscription(Odometry, ODOM_TOPIC, self._on_odom, qos_profile_sensor_data)
        self.create_timer(0.5, self._publish_status)
        self._worker: Optional[threading.Thread] = None
        self.get_logger().info(
            f'primitive_server up: geofence {self.runner.geofence.radius_m} m, heartbeat '
            f'{self.runner.heartbeat.timeout_s} s, nav_goal '
            f'{"on" if self.runner.nav_goal_enabled else "off"}')

    # -- inputs --

    def _on_heartbeat(self, m: String) -> None:
        self.runner.heartbeat.beat(time.monotonic(), heartbeat_session(m.data))

    def _on_origin(self, m: String) -> None:
        o, why = parse_origin(m.data)
        if o is None:
            self.get_logger().error(f'geofence origin ignored: {why}: {m.data[:200]!r}')
            return
        self.runner.heartbeat.bind(o['session'])
        self.runner.geofence.set_origin(o['x'], o['y'], o['session'])
        self.get_logger().info(f"geofence origin ({o['x']:.3f}, {o['y']:.3f}) session "
                               f"{o['session']}")

    def _on_odom(self, m: Odometry) -> None:
        pose = (m.pose.pose.position.x, m.pose.pose.position.y, _yaw(m.pose.pose.orientation))
        if not all(math.isfinite(v) for v in pose):
            return
        stamp = float(m.header.stamp.sec) + 1e-9 * float(m.header.stamp.nanosec)
        with self._odom_lock:
            why = self._odom_watch.update(m.header.frame_id, stamp, pose,
                                          moving=self.runner.active is not None)
            self._odom, self._odom_t = pose, time.monotonic()
        if why is not None and self.runner.geofence.discontinuity is None:
            self.runner.geofence.mark_discontinuity(why)
            self.get_logger().error(f'odometry discontinuity ({why}): translating requests '
                                    'refused until a new geofence origin arrives')

    def odom_pose(self) -> Optional[tuple]:
        with self._odom_lock:
            if self._odom_t is None or time.monotonic() - self._odom_t > ODOM_FRESH_S:
                return None
            return self._odom

    def _on_request(self, msg: String) -> None:
        req, rejected = self.runner.try_begin(msg.data)
        if rejected is not None:
            self._publish(rejected)
            return
        self.get_logger().info(f'request {req.id}: {req.kind} {req.args}')
        self._worker = threading.Thread(target=self._work, args=(req,), daemon=True)
        self._worker.start()

    def _work(self, req) -> None:
        res = self.runner.run(req)
        self._publish(res)       # first: a logging failure must never swallow a result
        line = f"result {req.id}: ok={res['ok']} reason={res['reason']}"
        if res['ok']:
            self.get_logger().info(line)
        else:
            self.get_logger().warning(line)

    def _publish(self, res: dict) -> None:
        self._result_pub.publish(String(data=json.dumps(res, sort_keys=True)))

    def _publish_status(self) -> None:
        r = self.runner
        try:
            block = self.backend.motion_block()
        except Exception as exc:  # noqa: BLE001
            block = f'backend_error: {type(exc).__name__}'
        try:
            bridge = self.backend.bridge_flags()
        except Exception as exc:  # noqa: BLE001
            bridge = {'error': type(exc).__name__}
        age = r.heartbeat.age(time.monotonic())
        active = r.active
        g = r.geofence
        st = {'v': 1, 'busy': active is not None, 'phase': r.phase,
              'active_id': None if active is None else active.id,
              'active_kind': None if active is None else active.kind,
              'cancel_reason': r.cancel_reason if active is not None else None,
              'motion_block': block, 'last_safety': r.last_safety, 'bridge': bridge,
              'geofence': {'radius_m': g.radius_m, 'origin': g.origin, 'session': g.session,
                           'discontinuity': g.discontinuity},
              'session': r.heartbeat.session, 'session_bound': r.heartbeat.bound,
              'heartbeat_age_s': None if age is None else round(age, 3),
              'heartbeats_ignored': r.heartbeat.ignored,
              'odom': self.odom_pose()}
        self._status_pub.publish(String(data=json.dumps(st, sort_keys=True)))

    # -- shutdown: stop + release, never clears an e-stop --

    def stop_join_s(self) -> float:
        """Worst case for the active request to end after stopping is set: its remaining
        deadline, the cancel confirmation, the lease release, and a margin."""
        req = self.runner.active
        rest = 0.0 if req is None else req.deadline_s
        return rest + CANCEL_CONFIRM_S + RELEASE_MAX_S + STOP_MARGIN_S

    def stop(self) -> None:
        self.runner.stopping.set()
        w = self._worker
        if w is not None and w.is_alive():
            w.join(self.stop_join_s())
            if w.is_alive():
                self.get_logger().error('active request did not end in time; shutdown stop '
                                        'waits for its lease release (never concurrent)')
        try:
            self.backend.shutdown()
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f'shutdown stop failed: {exc}')


def main(args=None) -> None:
    # own signal handling: on SIGINT/SIGTERM the context must stay up while the active
    # primitive is stopped and the lease released (callbacks still land), then shut down
    from rclpy.signals import SignalHandlerOptions

    seen = []

    def _term(_sig, _frm):
        if not seen:          # the first signal starts the stop; later ones must not abort it
            seen.append(_sig)
            raise KeyboardInterrupt
    signal.signal(signal.SIGINT, _term)
    signal.signal(signal.SIGTERM, _term)
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = PrimitiveServer()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    spin = threading.Thread(target=ex.spin, daemon=True)
    spin.start()
    try:
        while rclpy.ok() and spin.is_alive():
            spin.join(0.5)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # the executor keeps spinning while the worker stops, so its callbacks still land
        node.stop()
        ex.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
