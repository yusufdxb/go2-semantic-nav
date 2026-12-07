"""RosTransport against a ROS 2 fake primitive server (separate process, isolated ROS_DOMAIN_ID).

Skipped where rclpy is not importable. Proves the real transport code: heartbeat reaches the server,
request/result round trip, /odom pose, guardian/bridge JSON, publisher count and topic rate.
"""
import math
import os
import random
import subprocess
import sys
import time

import pytest

rclpy = pytest.importorskip("rclpy")
HERE = os.path.dirname(os.path.abspath(__file__))


def test_ros_transport_roundtrip(monkeypatch):
    dom = str(random.randint(100, 200))
    monkeypatch.setenv("ROS_DOMAIN_ID", dom)
    srv = subprocess.Popen([sys.executable, os.path.join(HERE, "fake", "fake_primitive_server_ros.py")],
                           env=dict(os.environ, ROS_DOMAIN_ID=dom), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    from transport import RosTransport
    tx = None
    try:
        tx = RosTransport()
        alive = {"t": time.monotonic()}
        tx.start_heartbeat(lambda: alive["t"], "T")
        t_end = time.monotonic() + 20
        while time.monotonic() < t_end and (tx.pose() is None or tx.bridge() is None):
            alive["t"] = time.monotonic()
            time.sleep(0.05)
        assert tx.pose() is not None and tx.guardian()["state"] == "UNBOUND"
        assert tx.bridge()["estopped"] is False
        for _ in range(30):
            alive["t"] = time.monotonic()
            time.sleep(0.05)
        tx.send({"v": 1, "id": "r1", "kind": "turn", "args": {"rad": 0.5}, "deadline_s": 5})
        res = None
        t_end = time.monotonic() + 10
        while res is None and time.monotonic() < t_end:
            alive["t"] = time.monotonic()
            res = tx.result("r1")
            time.sleep(0.02)
        assert res and res["ok"], res
        assert res["hb_count"] >= 2
        time.sleep(0.3)
        assert math.isclose(tx.pose()[2], 0.5, abs_tol=1e-3)
        assert tx.publisher_count("/odom") == 1
        assert tx.topic_rates(["/odom"], 1.0)["/odom"] > 20
        assert tx.lowstate()["soc"] is None    # no /lowstate here: battery Unknown, not a crash
    finally:
        if tx:
            tx.close()
        srv.terminate()
        srv.wait(timeout=10)
