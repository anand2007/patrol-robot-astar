#!/usr/bin/env python3
"""
patrol_robot_ros2.py
====================
ROS 2 Nav2 integration for the patrol robot simulation.

This node replicates the patrol logic from patrol_robot.py but uses
the Nav2 NavigateToPose action to drive a real (or Gazebo-simulated)
robot through the same waypoints.

Prerequisites
-------------
    sudo apt install ros-humble-navigation2 ros-humble-nav2-bringup
    pip install transforms3d

Usage
-----
    # In one terminal: launch your robot + Nav2 stack
    ros2 launch nav2_bringup navigation_launch.py

    # In another terminal: run this patrol node
    ros2 run <your_package> patrol_robot_ros2.py

    # Or run directly:
    python3 patrol_robot_ros2.py

Waypoint coordinates are in the MAP frame (metres).
Adjust WAYPOINTS to match your map.
"""

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.duration import Duration

from nav2_msgs.action import NavigateToPose
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import Header

import math
import csv
from datetime import datetime
from dataclasses import dataclass
from typing import List

# ---------------------------------------------------------------------------
# Waypoint definitions — edit these to match your map frame coordinates
# ---------------------------------------------------------------------------

@dataclass
class Waypoint:
    name: str
    x: float   # metres, map frame
    y: float   # metres, map frame
    yaw: float = 0.0  # heading in radians (0 = facing +X)


# Default waypoints matching the simulation layout scaled to a 10×10 m map.
# Modify these to match your actual Gazebo world / real environment.
WAYPOINTS: List[Waypoint] = [
    Waypoint("BASE",       1.0,  1.0,  0.0),
    Waypoint("SECTOR-A",   8.0,  1.5,  0.0),
    Waypoint("SECTOR-B",   8.5,  7.5,  1.57),
    Waypoint("SECTOR-C",   5.0,  9.0,  3.14),
    Waypoint("SECTOR-D",   1.5,  7.5, -1.57),
    Waypoint("CHECKPOINT", 4.5,  4.5,  0.0),
]

LOG_FILE = "patrol_log_ros2.csv"
PATROL_CYCLES = 3


# ---------------------------------------------------------------------------
# Helper: yaw → quaternion (z, w components only — 2D navigation)
# ---------------------------------------------------------------------------

def yaw_to_quaternion(yaw: float):
    """Convert a yaw angle (radians) to a geometry_msgs quaternion."""
    from geometry_msgs.msg import Quaternion
    q = Quaternion()
    q.x = 0.0
    q.y = 0.0
    q.z = math.sin(yaw / 2.0)
    q.w = math.cos(yaw / 2.0)
    return q


# ---------------------------------------------------------------------------
# Patrol node
# ---------------------------------------------------------------------------

class PatrolNode(Node):
    """
    Sends NavigateToPose goals to Nav2 for each waypoint in sequence,
    completing PATROL_CYCLES full loops and logging every visit to CSV.
    """

    def __init__(self):
        super().__init__("patrol_robot_node")

        self._nav_client = ActionClient(self, NavigateToPose, "navigate_to_pose")

        self._cycle = 0
        self._total_distance = 0.0
        self._prev_wp: Waypoint = WAYPOINTS[0]
        self._log_rows: List[dict] = []

        self._init_log()
        self.get_logger().info(
            f"PatrolNode started — {len(WAYPOINTS)} waypoints, "
            f"{PATROL_CYCLES} cycles"
        )

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(self):
        """Execute all patrol cycles synchronously (spins internally)."""
        self.get_logger().info("Waiting for Nav2 action server …")
        if not self._nav_client.wait_for_server(timeout_sec=30.0):
            self.get_logger().error("Nav2 action server not available! Exiting.")
            return

        self.get_logger().info("Nav2 ready. Starting patrol.")

        for _ in range(PATROL_CYCLES):
            self._cycle += 1
            self.get_logger().info(f"=== Cycle {self._cycle} START ===")
            self._run_single_cycle()
            self.get_logger().info(
                f"=== Cycle {self._cycle} COMPLETE — "
                f"total dist: {self._total_distance:.2f} m ==="
            )

        self.get_logger().info(
            f"Patrol finished. Log saved to {LOG_FILE}"
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _run_single_cycle(self):
        route = WAYPOINTS[1:] + [WAYPOINTS[0]]   # visit all, return to BASE
        for wp in route:
            success = self._navigate_to(wp)
            status = "RETURNED" if wp.name == WAYPOINTS[0].name else "VISITED"
            dist = self._euclidean(self._prev_wp, wp)
            self._total_distance += dist

            if success:
                self.get_logger().info(
                    f"  ✓ {status}: {wp.name} ({wp.x:.2f}, {wp.y:.2f})"
                    f"  dist={dist:.2f} m"
                )
            else:
                self.get_logger().warn(
                    f"  ✗ FAILED to reach {wp.name} — continuing patrol"
                )

            self._log_visit(self._cycle, wp, dist, status if success else "FAILED")
            self._prev_wp = wp

    def _navigate_to(self, wp: Waypoint) -> bool:
        """
        Send a NavigateToPose goal and block until the robot arrives
        (or the action fails / is cancelled).
        Returns True on success, False otherwise.
        """
        goal = NavigateToPose.Goal()

        pose = PoseStamped()
        pose.header = Header()
        pose.header.frame_id = "map"
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.pose.position.x = wp.x
        pose.pose.position.y = wp.y
        pose.pose.position.z = 0.0
        pose.pose.orientation = yaw_to_quaternion(wp.yaw)

        goal.pose = pose

        self.get_logger().info(
            f"  → Navigating to {wp.name} ({wp.x:.2f}, {wp.y:.2f})"
        )

        send_goal_future = self._nav_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_goal_future)

        goal_handle = send_goal_future.result()
        if not goal_handle.accepted:
            self.get_logger().warn(f"  Goal to {wp.name} was REJECTED by Nav2")
            return False

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)

        result = result_future.result()
        # NavigateToPose result status: 4 = SUCCEEDED
        return result.status == 4

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _init_log(self):
        with open(LOG_FILE, "w", newline="") as f:
            csv.writer(f).writerow(
                ["cycle", "waypoint", "x", "y",
                 "timestamp", "distance_from_prev", "status"]
            )

    def _log_visit(self, cycle: int, wp: Waypoint, dist: float, status: str):
        row = {
            "cycle": cycle,
            "waypoint": wp.name,
            "x": round(wp.x, 3),
            "y": round(wp.y, 3),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "distance_from_prev": round(dist, 3),
            "status": status,
        }
        self._log_rows.append(row)
        with open(LOG_FILE, "a", newline="") as f:
            csv.writer(f).writerow(list(row.values()))

    @staticmethod
    def _euclidean(a: Waypoint, b: Waypoint) -> float:
        return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = PatrolNode()
    try:
        node.run()
    except KeyboardInterrupt:
        node.get_logger().info("Patrol interrupted by user.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
