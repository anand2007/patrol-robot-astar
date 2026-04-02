"""
patrol_robot.py
===============
Simulates a patrolling robot that:
  - Visits a predefined list of waypoints in order
  - Dynamically detects and avoids rectangular obstacles using A*
  - Returns to the starting position after each patrol cycle
  - Logs every visited waypoint with a timestamp to a CSV file

Usage
-----
    python patrol_robot.py                          # 3-cycle patrol, no visuals
    python patrol_robot.py --cycles 5              # 5 patrol cycles
    python patrol_robot.py --visualize             # matplotlib animation
    python patrol_robot.py --dynamic               # surprise obstacle mid-patrol
    python patrol_robot.py --cycles 2 --dynamic --visualize
"""

import heapq
import math
import time
import csv
import argparse
import threading
from datetime import datetime
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Waypoint:
    name: str
    x: float   # world-space [0, 100]
    y: float   # world-space [0, 100]

    def __repr__(self):
        return f"{self.name}({self.x:.1f}, {self.y:.1f})"


@dataclass
class Obstacle:
    """
    Axis-aligned rectangular obstacle.
    All coordinates are in world-space [0, 100].
    """
    x: float       # top-left x
    y: float       # top-left y
    width: float
    height: float

    def __repr__(self):
        return f"Obstacle(x={self.x}, y={self.y}, w={self.width}, h={self.height})"


@dataclass
class PatrolLog:
    cycle: int
    waypoint_name: str
    x: float
    y: float
    timestamp: str
    distance_from_prev: float
    status: str   # "VISITED" | "RETURNED"


# ---------------------------------------------------------------------------
# Grid & pathfinding
# ---------------------------------------------------------------------------

GRID_W, GRID_H = 50, 50   # logical grid resolution


def world_to_grid(x: float, y: float) -> Tuple[int, int]:
    """Map world coordinates [0, 100] → grid coordinates [0, GRID_W/H)."""
    gx = max(0, min(GRID_W - 1, int(x / 100 * GRID_W)))
    gy = max(0, min(GRID_H - 1, int(y / 100 * GRID_H)))
    return gx, gy


def grid_to_world(gx: int, gy: int) -> Tuple[float, float]:
    """Map grid coordinates back to world-space centre of the cell."""
    return gx / GRID_W * 100, gy / GRID_H * 100


def _heuristic(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


def _build_blocked(obstacles: List[Obstacle]) -> frozenset:
    """
    Rasterise all obstacles onto the grid once and return a frozenset of
    blocked (gx, gy) pairs.  Obstacle coords are in world-space [0, 100]
    so they are converted via world_to_grid before marking cells.
    """
    blocked = set()
    for obs in obstacles:
        # Convert obstacle corners to grid indices
        gx_min, gy_min = world_to_grid(obs.x, obs.y)
        gx_max, gy_max = world_to_grid(obs.x + obs.width, obs.y + obs.height)
        for gx in range(gx_min, gx_max + 1):
            for gy in range(gy_min, gy_max + 1):
                if 0 <= gx < GRID_W and 0 <= gy < GRID_H:
                    blocked.add((gx, gy))
    return frozenset(blocked)


def a_star(
    start: Tuple[int, int],
    goal: Tuple[int, int],
    blocked: frozenset,
) -> Optional[List[Tuple[int, int]]]:
    """
    A* over a GRID_W × GRID_H integer grid with 8-directional movement.

    Parameters
    ----------
    start, goal : (gx, gy) grid coordinates
    blocked     : pre-built frozenset of impassable grid cells

    Returns
    -------
    List of (gx, gy) cells from start to goal (inclusive), or None if
    no path exists.
    """
    open_heap: List[Tuple[float, Tuple[int, int]]] = []
    heapq.heappush(open_heap, (0.0, start))
    came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
    g_score: Dict[Tuple[int, int], float] = {start: 0.0}

    while open_heap:
        _, current = heapq.heappop(open_heap)

        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            path.append(start)
            path.reverse()
            return path

        cx, cy = current
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1),
                       (-1, -1), (1, -1), (-1, 1), (1, 1)]:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < GRID_W and 0 <= ny < GRID_H):
                continue
            if (nx, ny) in blocked:
                continue
            step_cost = math.sqrt(dx * dx + dy * dy)   # 1 or √2
            tentative_g = g_score[current] + step_cost
            if tentative_g < g_score.get((nx, ny), float("inf")):
                came_from[(nx, ny)] = current
                g_score[(nx, ny)] = tentative_g
                f = tentative_g + _heuristic((nx, ny), goal)
                heapq.heappush(open_heap, (f, (nx, ny)))

    return None   # no path found


def compute_path(
    src: Waypoint,
    dst: Waypoint,
    blocked: frozenset,
) -> List[Tuple[float, float]]:
    """
    Return the world-coordinate path from src to dst, avoiding all blocked
    grid cells.  Falls back to a straight line if A* finds no route.
    """
    gs = world_to_grid(src.x, src.y)
    gd = world_to_grid(dst.x, dst.y)
    grid_path = a_star(gs, gd, blocked)
    if grid_path is None:
        print(f"  [WARN] No A* path found from {src} → {dst}. Using straight line.")
        return [(src.x, src.y), (dst.x, dst.y)]
    return [grid_to_world(gx, gy) for gx, gy in grid_path]


# ---------------------------------------------------------------------------
# Robot
# ---------------------------------------------------------------------------

class PatrolRobot:
    """
    Autonomous patrolling robot.

    Parameters
    ----------
    waypoints   : ordered patrol route; robot returns to waypoints[0] after
                  visiting the last entry.
    obstacles   : static obstacles known at start-up; dynamic ones can be
                  added at any time via add_obstacle().
    speed       : world-units per simulated second (affects travel-time
                  calculation and log readability, not the real wall-clock
                  sleep which is capped for demo brevity).
    log_file    : CSV file where the patrol log is written.
    """

    def __init__(
        self,
        waypoints: List[Waypoint],
        obstacles: Optional[List[Obstacle]] = None,
        speed: float = 10.0,
        log_file: str = "patrol_log.csv",
    ):
        if len(waypoints) < 2:
            raise ValueError("At least 2 waypoints are required.")
        self.waypoints = waypoints
        self.obstacles: List[Obstacle] = list(obstacles or [])
        self.speed = speed
        self.log_file = log_file

        self.current_pos: Waypoint = waypoints[0]
        self.cycle: int = 0
        self.total_distance: float = 0.0
        self.log: List[PatrolLog] = []

        # Pre-build blocked set and path cache
        self._blocked: frozenset = _build_blocked(self.obstacles)
        self._path_cache: Dict[Tuple[str, str], List[Tuple[float, float]]] = {}

        self._init_log_file()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_obstacle(self, obs: Obstacle) -> None:
        """
        Dynamically insert an obstacle.
        Rebuilds the blocked-cell set and clears the path cache so the
        next leg is automatically re-routed around the new obstacle.
        """
        self.obstacles.append(obs)
        self._blocked = _build_blocked(self.obstacles)   # BUG FIX: rebuild once, not per A* call
        self._path_cache.clear()
        print(f"  [ENV] New obstacle at ({obs.x}, {obs.y}) "
              f"size {obs.width}×{obs.height}. Path cache cleared → re-routing.")

    def run(self, cycles: int = 1, sim_speed: float = 1.0) -> None:
        """
        Execute `cycles` full patrol loops.

        Parameters
        ----------
        cycles    : number of complete patrol cycles to run.
        sim_speed : simulation speed multiplier; higher values shorten the
                    real-time sleep between waypoints (> 1 = faster).
        """
        print("=" * 64)
        print(f"  PATROL ROBOT  |  {len(self.waypoints)} waypoints  |  "
              f"{cycles} cycle(s)  |  speed={self.speed} u/s  |  "
              f"sim_speed={sim_speed}×")
        print("=" * 64)

        for _ in range(cycles):
            self.cycle += 1
            print(f"\n── Cycle {self.cycle} start ──")
            self._run_single_cycle(sim_speed)
            print(f"── Cycle {self.cycle} complete.  "
                  f"Total distance so far: {self.total_distance:.1f} u ──")

        self._print_summary()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _run_single_cycle(self, sim_speed: float) -> None:
        """Visit every waypoint in order, then return to BASE."""
        route = self.waypoints[1:] + [self.waypoints[0]]
        for wp in route:
            self._travel_to(wp, sim_speed)

    def _travel_to(self, target: Waypoint, sim_speed: float) -> None:
        """Move to target, sleep proportionally, and log the arrival."""
        path = self._get_path(self.current_pos, target)
        dist = self._path_length(path)

        # BUG FIX: divide by sim_speed so --sim-speed actually speeds things up
        travel_time = dist / max(self.speed, 0.001) / max(sim_speed, 0.001)

        print(f"  → {target.name:12s}  dist={dist:6.1f} u  "
              f"ETA={travel_time:.2f}s  nodes={len(path)}")

        time.sleep(min(travel_time, 2.0))   # cap real sleep for demo brevity

        self.total_distance += dist
        self.current_pos = target

        status = "RETURNED" if target == self.waypoints[0] else "VISITED"
        entry = PatrolLog(
            cycle=self.cycle,
            waypoint_name=target.name,
            x=round(target.x, 2),
            y=round(target.y, 2),
            timestamp=datetime.now().isoformat(timespec="seconds"),
            distance_from_prev=round(dist, 2),
            status=status,
        )
        self.log.append(entry)
        self._append_log_row(entry)
        print(f"     ✓ {status} at {target}  [{entry.timestamp}]")

    def _get_path(
        self, src: Waypoint, dst: Waypoint
    ) -> List[Tuple[float, float]]:
        """Return a cached A* path, computing it on first request."""
        key = (src.name, dst.name)
        if key not in self._path_cache:
            self._path_cache[key] = compute_path(src, dst, self._blocked)
        return self._path_cache[key]

    @staticmethod
    def _path_length(path: List[Tuple[float, float]]) -> float:
        total = 0.0
        for i in range(1, len(path)):
            dx = path[i][0] - path[i - 1][0]
            dy = path[i][1] - path[i - 1][1]
            total += math.sqrt(dx * dx + dy * dy)
        return total

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _init_log_file(self) -> None:
        with open(self.log_file, "w", newline="") as f:
            csv.writer(f).writerow([
                "cycle", "waypoint", "x", "y",
                "timestamp", "distance_from_prev", "status",
            ])

    def _append_log_row(self, entry: PatrolLog) -> None:
        with open(self.log_file, "a", newline="") as f:
            csv.writer(f).writerow([
                entry.cycle, entry.waypoint_name, entry.x, entry.y,
                entry.timestamp, entry.distance_from_prev, entry.status,
            ])

    def _print_summary(self) -> None:
        print("\n" + "=" * 64)
        print(f"  PATROL SUMMARY  –  {self.cycle} cycle(s) completed")
        print("=" * 64)
        print(f"  Total distance  : {self.total_distance:.1f} units")
        print(f"  Log entries     : {len(self.log)}")
        print(f"  Log file        : {self.log_file}")
        print()
        header = f"  {'Cycle':>5}  {'Waypoint':<14} {'X':>6} {'Y':>6}  " \
                 f"{'Dist':>7}  {'Status':<10}  Timestamp"
        print(header)
        print("  " + "-" * (len(header) - 2))
        for e in self.log:
            print(f"  {e.cycle:>5}  {e.waypoint_name:<14} "
                  f"{e.x:>6.1f} {e.y:>6.1f}  "
                  f"{e.distance_from_prev:>7.1f}  "
                  f"{e.status:<10}  {e.timestamp}")
        print("=" * 64)


# ---------------------------------------------------------------------------
# Optional matplotlib visualiser
# ---------------------------------------------------------------------------

def visualize(robot: PatrolRobot, cycles: int = 2, sim_speed: float = 30.0) -> None:
    """Animate the patrol route using matplotlib FuncAnimation."""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
        from matplotlib.animation import FuncAnimation
    except ImportError:
        print("[WARN] matplotlib not installed.  Run:  pip install matplotlib")
        return

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_facecolor("#0d1117")
    fig.patch.set_facecolor("#0d1117")
    ax.set_title("Patrol Robot — A* Navigation", color="white", fontsize=14)
    ax.tick_params(colors="#666")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333")
    ax.grid(color="#ffffff08", linewidth=0.5)

    # Obstacles
    for obs in robot.obstacles:
        rect = mpatches.FancyBboxPatch(
            (obs.x, obs.y), obs.width, obs.height,
            boxstyle="square,pad=0", linewidth=1,
            edgecolor="#ff4444", facecolor="#3a0000", zorder=2,
        )
        ax.add_patch(rect)

    # Waypoints
    for i, wp in enumerate(robot.waypoints):
        color = "#00ff88" if i == 0 else "#00e5ff"
        ax.scatter(wp.x, wp.y, s=120, c=color, zorder=5)
        ax.annotate(wp.name, (wp.x, wp.y),
                    textcoords="offset points", xytext=(6, 6),
                    color=color, fontsize=8)

    # Planned route overlay (faint)
    for i in range(len(robot.waypoints)):
        j = (i + 1) % len(robot.waypoints)
        seg = compute_path(robot.waypoints[i], robot.waypoints[j], robot._blocked)
        ax.plot([p[0] for p in seg], [p[1] for p in seg],
                "-", color="#ffffff18", lw=1)

    # Robot marker + trail
    robot_dot, = ax.plot([], [], "o", color="#ffcc00", ms=12, zorder=10,
                         label="Robot")
    trail_line, = ax.plot([], [], "-", color="#ffcc0055", lw=1.5, zorder=4)
    ax.legend(loc="upper right", facecolor="#111", labelcolor="white",
              framealpha=0.6, fontsize=9)

    # Pre-compute full animation path
    # BUG FIX: update `src` correctly so each segment starts where the last ended
    full_path: List[Tuple[float, float]] = []
    src = robot.waypoints[0]
    route = (robot.waypoints[1:] + [robot.waypoints[0]]) * cycles
    for dst in route:
        seg = compute_path(src, dst, robot._blocked)
        full_path.extend(seg)
        src = dst   # ← was incorrectly assigned to a dead variable `src_wp`

    all_positions: List[Tuple[float, float]] = []
    STEPS = len(full_path)

    def update(frame):
        if frame >= STEPS:
            return robot_dot, trail_line
        pos = full_path[frame]
        all_positions.append(pos)
        robot_dot.set_data([pos[0]], [pos[1]])
        trail_line.set_data(
            [p[0] for p in all_positions],
            [p[1] for p in all_positions],
        )
        return robot_dot, trail_line

    interval = max(10, int(1000 / sim_speed / 10))
    ani = FuncAnimation(fig, update, frames=STEPS,
                        interval=interval, blit=True, repeat=False)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Scenario builder
# ---------------------------------------------------------------------------

def build_default_scenario() -> Tuple[List[Waypoint], List[Obstacle]]:
    """Return the default 6-waypoint route and 3 static obstacles."""
    waypoints = [
        Waypoint("BASE",        10,  10),
        Waypoint("SECTOR-A",    80,  15),
        Waypoint("SECTOR-B",    85,  75),
        Waypoint("SECTOR-C",    50,  90),
        Waypoint("SECTOR-D",    15,  75),
        Waypoint("CHECKPOINT",  45,  45),
    ]
    obstacles = [
        Obstacle(25, 20, 12, 18),   # central-left block
        Obstacle(55, 30, 15, 10),   # central-right block
        Obstacle(30, 60, 10, 15),   # lower-mid block
    ]
    return waypoints, obstacles


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Patrol Robot Simulation — A* path planning",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--cycles",    type=int,   default=3,
                        help="Number of patrol cycles")
    parser.add_argument("--speed",     type=float, default=10.0,
                        help="Robot speed in world-units/s")
    parser.add_argument("--sim-speed", type=float, default=20.0,
                        help="Simulation speed multiplier (higher = faster)")
    parser.add_argument("--log",       type=str,   default="patrol_log.csv",
                        help="Output CSV log file")
    parser.add_argument("--visualize", action="store_true",
                        help="Show a matplotlib animation")
    parser.add_argument("--dynamic",   action="store_true",
                        help="Drop a surprise obstacle mid-patrol")
    args = parser.parse_args()

    waypoints, obstacles = build_default_scenario()
    robot = PatrolRobot(
        waypoints=waypoints,
        obstacles=obstacles,
        speed=args.speed,
        log_file=args.log,
    )

    if args.dynamic:
        def _drop_obstacle():
            # Wait for the first leg to finish, then inject a new obstacle
            time.sleep(max(1.0, 4.0 / args.sim_speed))
            robot.add_obstacle(Obstacle(60, 55, 8, 8))
        threading.Thread(target=_drop_obstacle, daemon=True).start()

    robot.run(cycles=args.cycles, sim_speed=args.sim_speed)

    if args.visualize:
        # Spin up a fresh robot for the animation (keeps patrol state clean)
        wp2, obs2 = build_default_scenario()
        vis_robot = PatrolRobot(waypoints=wp2, obstacles=obs2)
        visualize(vis_robot, cycles=min(args.cycles, 2), sim_speed=30.0)


if __name__ == "__main__":
    main()
