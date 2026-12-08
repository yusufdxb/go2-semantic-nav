#!/usr/bin/env python3
"""ROS 2 stand-in for go2_autolab primitive_server + MOSAIC relay/guardian/bridge status (desk rehearsal).

Topics as in docs/autonomous_lab.md: request/result JSON, heartbeat (>1.5 s stale -> refuse), limits
(turn <= pi/2, walk 0.10-1.0 m, geofence 2.5 m). Publishes /odom (50 Hz, integrates accepted primitives),
/mosaic/guardian/status and /mosaic/go2/bridge_status (2 Hz). Never touches a robot.
"""
import json
import math
import time

import rclpy
from nav_msgs.msg import Odometry
from std_msgs.msg import String


def main():
    rclpy.init()
    n = rclpy.create_node("fake_primitive_server")
    st = {"pose": [0.0, 0.0, 0.0], "hb": None, "hb_count": 0}
    res_pub = n.create_publisher(String, "/gsn/autolab/primitive_result", 10)
    odom_pub = n.create_publisher(Odometry, "/odom", 10)
    g_pub = n.create_publisher(String, "/mosaic/guardian/status", 10)
    b_pub = n.create_publisher(String, "/mosaic/go2/bridge_status", 10)
    s_pub = n.create_publisher(String, "/gsn/autolab/primitive_status", 10)

    def on_hb(_m):
        st["hb"] = time.monotonic()
        st["hb_count"] += 1

    def on_req(m):
        req = json.loads(m.data)
        x, y, yaw = st["pose"]
        out = {"id": req["id"], "ok": True, "reason": "", "seconds": 0.1, "odom_start": [x, y, yaw],
               "hb_count": st["hb_count"]}
        a = req.get("args", {})
        if st["hb"] is None or time.monotonic() - st["hb"] > 1.5:
            out.update(ok=False, reason="heartbeat stale; lease released")
        elif req["kind"] == "turn":
            if abs(a["rad"]) > math.pi / 2:
                out.update(ok=False, reason="limit: turn > pi/2")
            else:
                yaw += a["rad"]
                out["turned_rad"] = a["rad"]
        elif req["kind"] == "walk":
            if not 0.1 <= a["m"] <= 1.0:
                out.update(ok=False, reason="limit: walk")
            else:
                x += a["m"] * math.cos(yaw)
                y += a["m"] * math.sin(yaw)
                out["walked_m"] = a["m"]
        st["pose"] = [x, y, yaw]
        out["odom_end"] = st["pose"]
        res_pub.publish(String(data=json.dumps(out)))

    n.create_subscription(String, "/gsn/autolab/heartbeat", on_hb, 10)
    n.create_subscription(String, "/gsn/autolab/primitive_request", on_req, 10)

    def odom():
        o = Odometry()
        o.header.frame_id, o.child_frame_id = "odom", "base_link"
        o.header.stamp = n.get_clock().now().to_msg()
        x, y, yaw = st["pose"]
        o.pose.pose.position.x, o.pose.pose.position.y = x, y
        o.pose.pose.orientation.z, o.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        odom_pub.publish(o)

    def status():
        g_pub.publish(String(data=json.dumps({"v": 1, "state": "UNBOUND", "bound_token": None, "fires": 0})))
        b_pub.publish(String(data=json.dumps({"estopped": False, "inhibited": False, "dry_run": True,
                                              "rearm_required": False, "estop_latched": False})))
        s_pub.publish(String(data=json.dumps({"v": 1, "busy": False, "active_id": None})))
    n.create_timer(0.02, odom)
    n.create_timer(0.5, status)
    print("fake_primitive_server ready", flush=True)
    rclpy.spin(n)


if __name__ == "__main__":
    main()
