"""primitive_server: the autonomous lab runner's only motion path (docs/autonomous_lab.md).

Topics (std_msgs/String JSON unless noted):
  in   /gsn/autolab/primitive_request   one bounded request
  in   /gsn/autolab/heartbeat           runner heartbeat (any std_msgs/String, 2 Hz)
  in   /odom                            nav_msgs/Odometry (state relay), geofence and odom_start/end
  out  /gsn/autolab/primitive_result    one result per request (rejections included)
  out  /gsn/autolab/primitive_status    2 Hz: busy, active id, safety block, geofence, heartbeat age
  srv  ~/reset_geofence_origin          std_srvs/Trigger: origin = current /odom pose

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
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String
from std_srvs.srv import Trigger

from .primitive_logic import (GEOFENCE_M_DEFAULT, HEARTBEAT_TIMEOUT_S, Geofence, Heartbeat,
                              Runner)

REQUEST_TOPIC = '/gsn/autolab/primitive_request'
RESULT_TOPIC = '/gsn/autolab/primitive_result'
STATUS_TOPIC = '/gsn/autolab/primitive_status'
HEARTBEAT_TOPIC = '/gsn/autolab/heartbeat'
ODOM_TOPIC = '/odom'
ODOM_FRESH_S = 0.5


def _yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class PrimitiveServer(Node):
    def __init__(self, backend_factory=None, **kw) -> None:
        super().__init__('autolab_primitive_server', **kw)
        self.declare_parameter('geofence_m', GEOFENCE_M_DEFAULT)
        self.declare_parameter('geofence_origin', [0.0])   # [x, y] or [0.0] = first request
        self.declare_parameter('heartbeat_timeout_s', HEARTBEAT_TIMEOUT_S)
        self.declare_parameter('enable_nav_goal', False)
        self.declare_parameter('expect_dry_run', 'any')     # any | true | false (bridge_status)
        self.declare_parameter('turn_fallback', False)
        p = lambda n: self.get_parameter(n).value  # noqa: E731
        origin = list(p('geofence_origin') or [])
        self._odom: Optional[tuple] = None
        self._odom_t: Optional[float] = None
        self._odom_lock = threading.Lock()
        if backend_factory is None:
            from .mosaic_backend import MosaicBackend
            backend = MosaicBackend(self, expect_dry_run=p('expect_dry_run'),
                                    turn_fallback=bool(p('turn_fallback')))
        else:
            backend = backend_factory(self)
        self.backend = backend
        self.runner = Runner(
            backend=backend, odom_pose=self.odom_pose,
            geofence=Geofence(float(p('geofence_m')),
                              tuple(origin[:2]) if len(origin) >= 2 else None),
            heartbeat=Heartbeat(float(p('heartbeat_timeout_s'))),
            nav_goal_enabled=bool(p('enable_nav_goal')))
        self._result_pub = self.create_publisher(String, RESULT_TOPIC, 10)
        self._status_pub = self.create_publisher(String, STATUS_TOPIC, 10)
        self.create_subscription(String, REQUEST_TOPIC, self._on_request, 10)
        self.create_subscription(String, HEARTBEAT_TOPIC,
                                 lambda _m: self.runner.heartbeat.beat(time.monotonic()), 10)
        self.create_subscription(Odometry, ODOM_TOPIC, self._on_odom, qos_profile_sensor_data)
        self.create_service(Trigger, '~/reset_geofence_origin', self._on_reset_origin)
        self.create_timer(0.5, self._publish_status)
        self._worker: Optional[threading.Thread] = None
        self.get_logger().info(
            f'primitive_server up: geofence {self.runner.geofence.radius_m} m, heartbeat '
            f'{self.runner.heartbeat.timeout_s} s, nav_goal '
            f'{"on" if self.runner.nav_goal_enabled else "off"}')

    # -- inputs --

    def _on_odom(self, m: Odometry) -> None:
        pose = (m.pose.pose.position.x, m.pose.pose.position.y, _yaw(m.pose.pose.orientation))
        if all(math.isfinite(v) for v in pose):
            with self._odom_lock:
                self._odom, self._odom_t = pose, time.monotonic()

    def odom_pose(self) -> Optional[tuple]:
        with self._odom_lock:
            if self._odom_t is None or time.monotonic() - self._odom_t > ODOM_FRESH_S:
                return None
            return self._odom

    def _on_reset_origin(self, _req, resp):
        pose = self.odom_pose()
        if pose is None:
            resp.success, resp.message = False, 'no fresh /odom pose'
        else:
            self.runner.geofence.set_origin(pose)
            resp.success, resp.message = True, json.dumps({'x': pose[0], 'y': pose[1]})
        return resp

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
        age = r.heartbeat.age(time.monotonic())
        st = {'v': 1, 'busy': r.active is not None,
              'active_id': None if r.active is None else r.active.id,
              'motion_block': block, 'last_safety': r.last_safety,
              'geofence': {'radius_m': r.geofence.radius_m, 'origin': r.geofence.origin},
              'heartbeat_age_s': None if age is None else round(age, 3),
              'odom': self.odom_pose()}
        self._status_pub.publish(String(data=json.dumps(st, sort_keys=True)))

    # -- shutdown: stop + release, never clears an e-stop --

    def stop(self, join_s: float = 8.0) -> None:
        self.runner.stopping.set()
        w = self._worker
        if w is not None and w.is_alive():
            w.join(join_s)
        try:
            self.backend.shutdown()
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f'shutdown stop failed: {exc}')


def main(args=None) -> None:
    # own signal handling: on SIGINT/SIGTERM the context must stay up while the active
    # primitive is stopped and the lease released (callbacks still land), then shut down
    from rclpy.signals import SignalHandlerOptions

    def _term(_sig, _frm):
        raise KeyboardInterrupt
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
