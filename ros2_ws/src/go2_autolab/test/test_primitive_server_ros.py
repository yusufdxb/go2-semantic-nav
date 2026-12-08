"""In-process ROS test: primitive_server with the REAL MOSAIC backend (Go2Robot + Supervision
imported unmodified), the REAL mosaic_guard GuardianNode, and a FAKE bridge/robot (bridge_status,
/mosaic/posture, /scan, /odom, closed-loop cmd_rotate with rotate_result, e-stop latch).

Needs ROS 2 and the MOSAIC packages importable (on the desk: PYTHONPATH to an export of the
mosaic-go2 source); skipped otherwise. The fake bridge stands in for go2_bridge_node only: the
bridge's shield, Sport API and real odometry are not exercised here.
"""

import json
import os
import sys
import math
import time

import pytest

rclpy = pytest.importorskip('rclpy')
pytest.importorskip('mosaic_ros.adapters.go2_primitives')
pytest.importorskip('mosaic_guard.guardian_node')

from std_msgs.msg import Bool  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from autolab_rig import rig_context, wait_for  # noqa: E402


@pytest.fixture(scope='module')
def rig():
    with rig_context() as r:
        yield r


def test_0_no_origin_refuses_walk(rig):
    bridge, guardian, server, client = rig
    assert client.status['geofence']['origin'] is None
    client.send('w0', 'walk', {'m': 0.5})
    r = client.wait_result('w0')
    assert r['reason'] == 'rejected: geofence: no origin', r


def test_1_turn_request_to_result(rig):
    bridge, guardian, server, client = rig   # turns need no origin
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
    client.origin(0.0, 0.0, session='S1')
    assert wait_for(lambda: client.status['geofence']['origin'] == [0.0, 0.0]
                    and client.status['session_bound'], 5.0), client.status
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


def test_1d_blocking_start_keeps_the_lease(rig):
    """A start that blocks (Go2Robot._await_posture waits up to 1.0 s) is beaten meanwhile:
    no guardian fire, the turn completes."""
    bridge, guardian, server, client = rig
    robot = server.backend.robot
    orig = robot.start_turn

    def slow_start(*a, **kw):
        time.sleep(1.0)            # 4 x the 0.25 s lease liveness
        return orig(*a, **kw)
    fires0 = (client.guardian or {}).get('fires')
    robot.start_turn = slow_start
    try:
        client.send('t1d', 'turn', {'rad': -0.3})
        r = client.wait_result('t1d')
    finally:
        robot.start_turn = orig
    print('RESULT', json.dumps(r))
    assert r['ok'], r
    assert (client.guardian or {}).get('fires') == fires0
    assert (client.guardian or {}).get('state') != 'FIRED', client.guardian


def test_1e_odom_discontinuity_refuses_until_new_origin(rig):
    bridge, guardian, server, client = rig
    with bridge.lock:
        bridge.x += 1.0                     # odometry reset/jump while standing still
    assert wait_for(lambda: client.status['geofence']['discontinuity'] is not None, 3.0)
    client.send('w1e', 'walk', {'m': 0.3})
    r = client.wait_result('w1e')
    assert r['reason'] == 'rejected: geofence: odom discontinuity', r
    with bridge.lock:
        x, y = bridge.x, bridge.y
    client.origin(x, y)                     # same session republished (runner resume): still refused
    time.sleep(1.0)
    assert client.status['geofence']['discontinuity'] is not None
    client.send('w1e1', 'walk', {'m': 0.3})
    assert client.wait_result('w1e1')['reason'] == 'rejected: geofence: odom discontinuity'
    client.origin(x, y, session='S1e')      # only a new session starts from a clean geofence
    assert wait_for(lambda: client.status['geofence']['discontinuity'] is None, 3.0)
    client.send('w1e2', 'walk', {'m': 0.3})
    r = client.wait_result('w1e2')
    print('RESULT', json.dumps(r))
    assert not r['reason'].startswith('rejected'), r


def test_2_over_limit_rejected(rig):
    bridge, guardian, server, client = rig
    n = len(bridge.rotates)
    client.send('t2', 'turn', {'rad': 2.0})
    client.send('w2', 'walk', {'m': 1.5})
    assert client.wait_result('t2')['reason'].startswith('rejected: limit')
    assert client.wait_result('w2')['reason'].startswith('rejected: limit')
    assert len(bridge.rotates) == n


def test_3_busy_then_heartbeat_loss_cancels_and_releases(rig):
    """Heartbeats keep coming, but from another session: they keep nothing alive."""
    bridge, guardian, server, client = rig
    bridge.slow = True
    client.send('t3', 'turn', {'rad': 1.5})
    assert wait_for(lambda: (client.status or {}).get('busy'), 5.0)
    client.send('t3b', 'turn', {'rad': 0.3})
    assert client.wait_result('t3b')['reason'] == 'rejected: busy: t3'
    phases = []
    own = client.session
    client.session = 'OTHER'
    t_stop = time.monotonic()
    while not any(x.get('id') == 't3' for x in client.results) and \
            time.monotonic() - t_stop < 15.0:
        phases.append(client.status['phase'])
        time.sleep(0.05)
    r = client.wait_result('t3', 1.0)
    print('RESULT', json.dumps(r))
    client.session = own
    assert client.status['heartbeats_ignored'] > 0
    assert 'running' in phases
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
    assert wait_for(lambda: (client.status or {}).get('busy'), 5.0), [r for r in client.results if r.get('id') == 't4']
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
    assert wait_for(lambda: client.status['bridge'].get('estopped') is True, 3.0), client.status
    assert client.status['bridge']['estop_topic'] is True
    assert False not in bridge.estop_msgs   # nothing ever cleared the e-stop
