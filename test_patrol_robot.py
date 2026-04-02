"""
test_patrol_robot.py
====================
Unit tests for patrol_robot.py.

Run with:
    pytest test_patrol_robot.py -v
"""

import os
import csv
import math
import pytest
from patrol_robot import (
    Waypoint, Obstacle, PatrolRobot,
    a_star, world_to_grid, compute_path, _build_blocked,
    build_default_scenario,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_simple_robot(log_file="test_patrol_log.csv") -> PatrolRobot:
    """Minimal 2-waypoint robot with no obstacles for fast tests."""
    wps = [Waypoint("HOME", 0, 0), Waypoint("FAR", 80, 80)]
    return PatrolRobot(waypoints=wps, speed=1000.0, log_file=log_file)


# ---------------------------------------------------------------------------
# world_to_grid
# ---------------------------------------------------------------------------

class TestWorldToGrid:
    def test_origin(self):
        assert world_to_grid(0, 0) == (0, 0)

    def test_max(self):
        gx, gy = world_to_grid(100, 100)
        # Should clamp to GRID_W-1, GRID_H-1
        assert gx == 49 and gy == 49

    def test_midpoint(self):
        gx, gy = world_to_grid(50, 50)
        assert gx == 25 and gy == 25

    def test_negative_clamped(self):
        gx, gy = world_to_grid(-10, -10)
        assert gx == 0 and gy == 0


# ---------------------------------------------------------------------------
# A* pathfinding
# ---------------------------------------------------------------------------

class TestAStar:
    def test_finds_straight_path_no_obstacles(self):
        path = a_star((0, 0), (5, 0), frozenset())
        assert path is not None
        assert path[0] == (0, 0)
        assert path[-1] == (5, 0)

    def test_finds_path_around_wall(self):
        # Block an entire vertical strip from y=0 to y=4 at x=3
        blocked = frozenset((3, y) for y in range(5))
        path = a_star((0, 2), (6, 2), blocked)
        assert path is not None
        assert path[-1] == (6, 2)
        # Path must not go through the wall
        for cell in path:
            assert cell not in blocked

    def test_returns_none_when_goal_is_blocked(self):
        blocked = frozenset(
            (x, y) for x in range(5) for y in range(5)
        )
        result = a_star((0, 0), (2, 2), blocked)
        assert result is None

    def test_same_start_and_goal(self):
        path = a_star((5, 5), (5, 5), frozenset())
        assert path is not None
        assert path == [(5, 5)]

    def test_path_is_continuous(self):
        """Consecutive cells must be at most √2 apart (8-directional)."""
        path = a_star((0, 0), (10, 10), frozenset())
        assert path is not None
        for i in range(1, len(path)):
            dx = abs(path[i][0] - path[i-1][0])
            dy = abs(path[i][1] - path[i-1][1])
            assert dx <= 1 and dy <= 1, f"Non-adjacent cells at index {i}"


# ---------------------------------------------------------------------------
# _build_blocked (obstacle rasterisation)
# ---------------------------------------------------------------------------

class TestBuildBlocked:
    def test_obstacle_cells_are_blocked(self):
        obs = Obstacle(0, 0, 20, 20)   # world-space: covers grid (0,0)-(10,10)
        blocked = _build_blocked([obs])
        assert (0, 0) in blocked
        assert (5, 5) in blocked

    def test_cells_outside_obstacle_are_free(self):
        obs = Obstacle(0, 0, 10, 10)
        blocked = _build_blocked([obs])
        assert (49, 49) not in blocked

    def test_empty_obstacle_list(self):
        blocked = _build_blocked([])
        assert len(blocked) == 0

    def test_coordinate_space_consistency(self):
        """
        Obstacle at world (50,50) size (10,10) must block the grid cell
        that world_to_grid(50,50) maps to, not cell (50,50).
        """
        obs = Obstacle(50, 50, 10, 10)
        blocked = _build_blocked([obs])
        expected_cell = world_to_grid(50, 50)
        assert expected_cell in blocked
        # The raw world coordinate (50,50) should NOT appear in blocked
        # (it would be out-of-range for a 50×50 grid anyway)
        assert (50, 50) not in blocked


# ---------------------------------------------------------------------------
# Dynamic obstacle insertion
# ---------------------------------------------------------------------------

class TestDynamicObstacles:
    def test_add_obstacle_clears_path_cache(self):
        robot = make_simple_robot()
        # Warm up cache
        _ = robot._get_path(robot.waypoints[0], robot.waypoints[1])
        assert len(robot._path_cache) == 1
        robot.add_obstacle(Obstacle(10, 10, 5, 5))
        assert len(robot._path_cache) == 0

    def test_add_obstacle_rebuilds_blocked(self):
        robot = make_simple_robot()
        obs = Obstacle(40, 40, 10, 10)
        expected_cell = world_to_grid(40, 40)
        assert expected_cell not in robot._blocked
        robot.add_obstacle(obs)
        assert expected_cell in robot._blocked

    def test_path_avoids_newly_added_obstacle(self):
        wps = [Waypoint("A", 0, 50), Waypoint("B", 100, 50)]
        robot = PatrolRobot(waypoints=wps, speed=1000.0, log_file="test_dyn.csv")
        # Block a horizontal corridor; robot must find another route
        robot.add_obstacle(Obstacle(30, 40, 40, 20))
        path = robot._get_path(wps[0], wps[1])
        # Verify no path point falls inside the new obstacle
        for wx, wy in path:
            assert not (30 <= wx <= 70 and 40 <= wy <= 60), \
                f"Path goes through obstacle at ({wx:.1f}, {wy:.1f})"


# ---------------------------------------------------------------------------
# Patrol execution & CSV log
# ---------------------------------------------------------------------------

class TestPatrolLog:
    LOG = "test_output.csv"

    def teardown_method(self):
        if os.path.exists(self.LOG):
            os.remove(self.LOG)
        if os.path.exists("test_dyn.csv"):
            os.remove("test_dyn.csv")
        if os.path.exists("test_patrol_log.csv"):
            os.remove("test_patrol_log.csv")

    def test_log_row_count_matches_visits(self):
        """Each waypoint visit (including return to base) writes one CSV row."""
        wps = [
            Waypoint("BASE", 0, 0),
            Waypoint("P1", 50, 0),
            Waypoint("P2", 50, 50),
        ]
        robot = PatrolRobot(waypoints=wps, speed=1000.0, log_file=self.LOG)
        robot.run(cycles=2, sim_speed=1000.0)

        with open(self.LOG, newline="") as f:
            rows = list(csv.reader(f))
        # 1 header + (num_waypoints_excl_base * cycles) + cycles return legs
        # = 1 + 2*2 + 2 = 7
        data_rows = rows[1:]
        assert len(data_rows) == 6   # 2 waypoints + 1 return × 2 cycles

    def test_csv_has_correct_header(self):
        _ = PatrolRobot(
            waypoints=[Waypoint("A", 0, 0), Waypoint("B", 10, 10)],
            log_file=self.LOG,
        )
        with open(self.LOG, newline="") as f:
            header = next(csv.reader(f))
        assert header == ["cycle", "waypoint", "x", "y",
                          "timestamp", "distance_from_prev", "status"]

    def test_last_entry_is_returned_status(self):
        wps = [Waypoint("HOME", 0, 0), Waypoint("POINT", 30, 30)]
        robot = PatrolRobot(waypoints=wps, speed=1000.0, log_file=self.LOG)
        robot.run(cycles=1, sim_speed=1000.0)
        assert robot.log[-1].status == "RETURNED"
        assert robot.log[-1].waypoint_name == "HOME"

    def test_visited_entries_have_correct_status(self):
        wps = [Waypoint("HOME", 0, 0), Waypoint("A", 20, 0), Waypoint("B", 40, 0)]
        robot = PatrolRobot(waypoints=wps, speed=1000.0, log_file=self.LOG)
        robot.run(cycles=1, sim_speed=1000.0)
        statuses = [e.status for e in robot.log]
        assert statuses == ["VISITED", "VISITED", "RETURNED"]

    def test_total_distance_positive(self):
        robot = make_simple_robot(log_file=self.LOG)
        robot.run(cycles=1, sim_speed=1000.0)
        assert robot.total_distance > 0

    def test_cycle_counter_increments(self):
        robot = make_simple_robot(log_file=self.LOG)
        robot.run(cycles=3, sim_speed=1000.0)
        assert robot.cycle == 3


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_raises_with_single_waypoint(self):
        with pytest.raises(ValueError):
            PatrolRobot(waypoints=[Waypoint("ONLY", 0, 0)], log_file="x.csv")

    def test_default_scenario_builds_correctly(self):
        wps, obs = build_default_scenario()
        assert len(wps) == 6
        assert wps[0].name == "BASE"
        assert len(obs) == 3

    def test_path_length_zero_for_single_point(self):
        length = PatrolRobot._path_length([(5.0, 5.0)])
        assert length == 0.0

    def test_path_length_pythagorean(self):
        length = PatrolRobot._path_length([(0.0, 0.0), (3.0, 4.0)])
        assert abs(length - 5.0) < 1e-9
