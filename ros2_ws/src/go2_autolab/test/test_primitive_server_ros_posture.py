"""In-process ROS test (own rig: it latches the e-stop): the MOSAIC posture guard, wired as
mosaic_node does, aborts a primitive when the posture observer reports a fall mid-motion."""

import json
import os
import sys
import time

import pytest

rclpy = pytest.importorskip('rclpy')
pytest.importorskip('mosaic_ros.adapters.go2_primitives')
pytest.importorskip('mosaic_guard.guardian_node')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from autolab_rig import rig_context, wait_for  # noqa: E402


def test_fall_mid_turn_aborts_with_posture_unsafe():
    with rig_context() as (bridge, guardian, server, client):
        bridge.slow = True
        client.send('p1', 'turn', {'rad': 1.5})
        assert wait_for(lambda: client.status['phase'] == 'running', 5.0), client.status
        time.sleep(0.3)
        bridge.posture_override = 'LYING'
        r = client.wait_result('p1', 15.0)
        print('RESULT', json.dumps(r))
        assert not r['ok'], r
        assert r['safety'] == 'posture_unsafe: POSTURE_LYING', r
        assert r['reason'].startswith('posture_unsafe: POSTURE_LYING'), r
        # SupervisedSkill's safety cancel: Go2Robot latches the e-stop (MOSAIC behaviour)
        assert True in bridge.estop_msgs and False not in bridge.estop_msgs
        assert wait_for(lambda: not client.status['busy'], 8.0)
