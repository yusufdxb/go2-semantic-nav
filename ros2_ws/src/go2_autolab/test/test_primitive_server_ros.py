"""In-process ROS test: primitive_server with the REAL MOSAIC backend (Go2Robot + Supervision
imported unmodified), the REAL mosaic_guard GuardianNode, and a FAKE bridge/robot (bridge_status,
/mosaic/posture, /scan, /odom, closed-loop cmd_rotate with rotate_result, e-stop latch).

Needs ROS 2 and the MOSAIC packages importable (on the desk: PYTHONPATH to an export of the
mosaic-go2 source); skipped otherwise. The fake bridge stands in for go2_bridge_node only: the
bridge's shield, Sport API and real odometry are not exercised here.
"""

import json
import math
import os
import threading
import time

import pytest

rclpy = pytest.importorskip('rclpy')
pytest.importorskip('mosaic_ros.adapters.go2_primitives')
guardian_node = pytest.importorskip('mosaic_guard.guardian_node')

from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from sensor_msgs.msg import LaserScan  # noqa: E402
from std_msgs.msg import Bool, Float64, Float64MultiArray, String  # noqa: E402

from go2_autolab import primitive_server as ps  # noqa: E402

GOOD_BRIDGE = {'dry_run': True, 'estopped': False, 'start_latched': False, 'estop_latched': False,
               'rearm_required': False, 'inhibited': False, 'motion_mode_verified': True,
               'authority_enabled': True, 'authority_topic': '/mosaic/motion_authority',
               'authority_name': 'come_here', 'authority_owned': True, 'moving': False,
               'first_motion_hold': False, 'shield_enforced': True, 'shield_estopped': False}


class FakeBridge(Node):
    """go2_bridge_node stand-in. Named like it so the parameter service Go2Robot queries
    (/go2_bridge_node/get_parameters) exists. Never publishes on a command topic."""

    RATE = 1.0   # rad/s

    def __init__(self):
        super().__init__('go2_bridge_node')
        for k, v in (('sit_api_id', 1005), ('stand_api_id', 1006),
                     ('enable_posture_commands', True), ('max_yaw_rate', 0.6)):
            self.declare_parameter(k, v)
        self.lock = threading.Lock()
        self.x = self.y = self.yaw = 0.0
        self.rate_now = 0.0
        self.target = None            # (target_rad, yaw_goal, sign)
        self.slow = False             # True: turns stall (never reach), for cancel tests
        self.estopped = False
        self.vx, self.vel_t = 0.0, 0.0
        self.estop_msgs = []
        self.rotates = []
        self.status_pub = self.create_publisher(String, '/mosaic/go2/bridge_status', 10)
        self.posture_pub = self.create_publisher(String, '/mosaic/posture', 10)
        self.rot_pub = self.create_publisher(String, '/mosaic/go2/rotate_result', 10)
        self.scan_pub = self.create_publisher(LaserScan, '/scan', 10)
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)
        self.create_subscription(Float64, '/mosaic/go2/cmd_rotate', self.on_rotate, 10)
        self.create_subscription(Float64MultiArray, '/mosaic/go2/cmd_velocity', self.on_vel, 10)
        self.create_subscription(Bool, '/mosaic/go2/estop', self.on_estop, 10)
        self.create_timer(0.02, self.step)
        self.create_timer(0.1, self.pub_scan)
        self.create_timer(0.2, self.pub_status)

    def on_rotate(self, m):
        with self.lock:
            r = float(m.data)
            self.rotates.append(r)
            if not self.estopped:
                self.target = (r, self.yaw + r, 1.0 if r > 0 else -1.0)

    def on_vel(self, m):
        with self.lock:   # any velocity command preempts a rotate (no result), as the bridge does
            if self.target is not None and list(m.data) == [0.0, 0.0]:
                self.target = None
            if not self.estopped:
                self.vx, self.vel_t = float(m.data[0]), time.monotonic()

    def on_estop(self, m):
        with self.lock:
            self.estop_msgs.append(bool(m.data))
            if m.data:
                self.estopped, self.target = True, None

    def step(self):
        dt = 0.02
        res = None
        with self.lock:
            self.rate_now = 0.0
            if self.target is not None:
                tgt, goal, sign = self.target
                rate = 0.05 if self.slow else self.RATE
                self.rate_now = sign * rate
                self.yaw += sign * rate * dt
                if sign * (goal - self.yaw) <= 0.0:
                    self.yaw, self.target, self.rate_now = goal, None, 0.0
                    res = {'target_rad': round(tgt, 3), 'mode': 'closed_loop',
                           'reason': 'reached', 'turned_rad': round(tgt, 3), 'seconds': 1.0}
            if time.monotonic() - self.vel_t > 0.5:     # the bridge's 0.5 s velocity watchdog
                self.vx = 0.0
            self.x += self.vx * dt * math.cos(self.yaw)
            self.y += self.vx * dt * math.sin(self.yaw)
            state = 'MOVING' if (self.rate_now or self.vx) else 'STANDING_STILL'
            post = {'state': state, 'body_height_m': 0.32, 'speed_mps': self.vx,
                    'yaw_rps': self.rate_now, 'yaw_rad': self.yaw, 'error_code': 100,
                    'age_s': 0.0, 'calibrated': True}
            x, y, yaw = self.x, self.y, self.yaw
        self.posture_pub.publish(String(data=json.dumps(post)))
        o = Odometry()
        o.header.frame_id = 'odom'
        o.pose.pose.position.x, o.pose.pose.position.y = x, y
        o.pose.pose.orientation.z, o.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        self.odom_pub.publish(o)
        if res is not None:
            self.rot_pub.publish(String(data=json.dumps(res)))

    def pub_scan(self):
        s = LaserScan()
        s.header.stamp = self.get_clock().now().to_msg()
        s.header.frame_id = 'base_link'
        s.angle_min, s.angle_max = -math.pi, math.pi
        s.angle_increment = 2 * math.pi / 360
        s.range_min, s.range_max = 0.1, 20.0
        s.ranges = [8.0] * 360
        self.scan_pub.publish(s)

    def pub_status(self):
        with self.lock:
            st = dict(GOOD_BRIDGE, estopped=self.estopped, estop_latched=self.estopped,
                      moving=self.target is not None)
        self.status_pub.publish(String(data=json.dumps(st)))


class Client(Node):
    def __init__(self):
        super().__init__('autolab_test_client')
        self.results, self.status = [], None
        self.beating = True
        self.req_pub = self.create_publisher(String, ps.REQUEST_TOPIC, 10)
        self.hb_pub = self.create_publisher(String, ps.HEARTBEAT_TOPIC, 10)
        self.create_subscription(String, ps.RESULT_TOPIC,
                                 lambda m: self.results.append(json.loads(m.data)), 10)
        self.create_subscription(String, ps.STATUS_TOPIC,
                                 lambda m: setattr(self, 'status', json.loads(m.data)), 10)
        self.guardian = None
        self.create_subscription(String, '/mosaic/guardian/status',
                                 lambda m: setattr(self, 'guardian', json.loads(m.data)), 10)
        self.create_timer(0.5, self.beat)

    def beat(self):
        if self.beating:
            self.hb_pub.publish(String(data='{}'))

    def send(self, rid, kind, args=None, **kw):
        self.req_pub.publish(String(data=json.dumps(
            {'v': 1, 'id': rid, 'kind': kind, 'args': args or {}, **kw})))

    def wait_result(self, rid, timeout=20.0):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            for r in self.results:
                if r.get('id') == rid:
                    return r
            time.sleep(0.05)
        raise AssertionError(f'no result for {rid}; status {self.status}')


def wait_for(pred, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.05)
    return False


@pytest.fixture(scope='module')
def rig():
    # never on the lab network: this test publishes on the real MOSAIC command topic names
    os.environ['ROS_LOCALHOST_ONLY'] = '1'
    os.environ['ROS_DOMAIN_ID'] = os.environ.get('AUTOLAB_TEST_DOMAIN_ID', '87')
    rclpy.init()
    bridge = FakeBridge()
    guardian = guardian_node.GuardianNode()
    server = ps.PrimitiveServer()
    client = Client()
    ex = MultiThreadedExecutor(num_threads=6)
    for n in (bridge, guardian, server, client):
        ex.add_node(n)
    th = threading.Thread(target=ex.spin, daemon=True)
    th.start()
    assert wait_for(lambda: client.status is not None and client.status['motion_block'] is None
                    and client.status['odom'] is not None, 15.0), client.status
    time.sleep(1.0)
    yield bridge, guardian, server, client
    server.stop()
    ex.shutdown()
    for n in (bridge, guardian, server, client):
        n.destroy_node()
    rclpy.shutdown()


def test_1_turn_request_to_result(rig):
    bridge, guardian, server, client = rig
    client.send('t1', 'turn', {'rad': 0.5})
    r = client.wait_result('t1')
    print('RESULT', json.dumps(r))
    assert r['ok'], r
    assert r['turned_rad'] == pytest.approx(0.5, abs=0.01)
    assert r['odom_start'] is not None and r['odom_end'] is not None
    assert r['odom_end']['yaw'] - r['odom_start']['yaw'] == pytest.approx(0.5, abs=0.05)
    assert bridge.rotates == [0.5]
    # the lease was released: the guardian is not bound to the server any more
    assert wait_for(lambda: (client.guardian or {}).get('bound_token') is None, 3.0), \
        client.guardian


def test_1b_walk_request_to_result(rig):
    bridge, guardian, server, client = rig
    time.sleep(1.0)
    client.send('w1', 'walk', {'m': 0.5})
    r = client.wait_result('w1', 20.0)
    print('RESULT', json.dumps(r))
    assert r['ok'], r
    assert r['walked_m'] == pytest.approx(0.5, abs=0.12)
    d = math.hypot(r['odom_end']['x'] - r['odom_start']['x'],
                   r['odom_end']['y'] - r['odom_start']['y'])
    assert d == pytest.approx(0.5, abs=0.15)


def test_1c_geofence_refuses_walk_out(rig):
    bridge, guardian, server, client = rig
    server.runner.geofence.radius_m = 0.6     # the robot is now about 0.5 m from the origin
    try:
        client.send('w1c', 'walk', {'m': 1.0})
        r = client.wait_result('w1c')
        assert r['reason'].startswith('rejected: geofence'), r
    finally:
        server.runner.geofence.radius_m = 2.5


def test_2_over_limit_rejected(rig):
    bridge, guardian, server, client = rig
    n = len(bridge.rotates)
    client.send('t2', 'turn', {'rad': 2.0})
    client.send('w2', 'walk', {'m': 1.5})
    assert client.wait_result('t2')['reason'].startswith('rejected: limit')
    assert client.wait_result('w2')['reason'].startswith('rejected: limit')
    assert len(bridge.rotates) == n


def test_3_busy_then_heartbeat_loss_cancels_and_releases(rig):
    bridge, guardian, server, client = rig
    bridge.slow = True
    client.send('t3', 'turn', {'rad': 1.5})
    assert wait_for(lambda: (client.status or {}).get('busy'), 5.0)
    client.send('t3b', 'turn', {'rad': 0.3})
    assert client.wait_result('t3b')['reason'] == 'rejected: busy: t3'
    client.beating = False
    t_stop = time.monotonic()
    r = client.wait_result('t3', 15.0)
    print('RESULT', json.dumps(r))
    client.beating = True
    bridge.slow = False
    assert not r['ok'] and r['reason'].startswith('autolab: heartbeat lost'), r
    assert time.monotonic() - t_stop < 8.0
    assert wait_for(lambda: (client.guardian or {}).get('bound_token') is None, 5.0), \
        client.guardian
    assert True not in bridge.estop_msgs   # a heartbeat cancel never latches the e-stop


def test_4_estop_ends_primitive_and_blocks(rig):
    bridge, guardian, server, client = rig
    assert wait_for(lambda: client.status['motion_block'] is None and
                    not client.status['busy'], 5.0), client.status
    time.sleep(1.0)
    bridge.slow = True
    client.send('t4', 'turn', {'rad': 1.5})
    assert wait_for(lambda: (client.status or {}).get('busy'), 5.0)
    time.sleep(0.5)
    op = client.create_publisher(Bool, '/mosaic/go2/estop', 10)   # the operator's e-stop
    op.publish(Bool(data=True))
    r = client.wait_result('t4', 15.0)
    print('RESULT', json.dumps(r))
    assert not r['ok'] and r['safety'], r
    client.send('t5', 'turn', {'rad': 0.3})
    r5 = client.wait_result('t5')
    print('RESULT', json.dumps(r5))
    assert not r5['ok'] and r5['reason'].startswith('blocked: '), r5
    assert False not in bridge.estop_msgs   # nothing ever cleared the e-stop
