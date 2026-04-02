# Design Notes — Patrol Robot

## 1. Why A\* ?

The project requires the robot to dynamically re-route around obstacles that can appear at runtime. Three candidate algorithms were considered:

| Algorithm | Completeness | Optimality | Notes |
|---|---|---|---|
| BFS | ✓ | ✗ (unweighted) | Diagonal moves cost the same as cardinal — paths are not shortest in Euclidean terms |
| Greedy best-first | ✓ | ✗ | Fast but can produce sub-optimal paths that detour unnecessarily |
| **A\*** | ✓ | ✓ | Optimal with an admissible heuristic; well-established in robotics |
| Dijkstra | ✓ | ✓ | A\* with h=0 — strictly slower since it explores in all directions equally |

A\* with the Euclidean distance heuristic is admissible (never overestimates) and consistent on a uniform grid, so it is both complete and optimal. It is the industry-standard choice for grid-based path planning in mobile robotics (e.g., ROS 2 Nav2 uses a variant of A\* as its global planner).

---

## 2. Grid resolution trade-offs

The simulation uses a **50×50 logical grid** (configurable via `GRID_W`, `GRID_H`).

- **Too coarse** (e.g. 10×10): paths look jagged; small obstacles may be missed or over-represented.
- **Too fine** (e.g. 500×500): A\* explores up to N² nodes; becomes slow for real-time re-routing on dynamic obstacles.
- **50×50**: ~2 500 cells — A\* runs in under 1 ms on any modern CPU, giving instant re-route on `add_obstacle()`.

World coordinates [0, 100] map to grid indices [0, 49] via a simple linear scale (`world_to_grid`). Obstacle coordinates are also stored in world-space and converted during the blocked-cell rasterisation step, keeping the rest of the code independent of grid resolution.

---

## 3. Path cache

Computing A\* for every leg on every cycle would be wasteful when the environment is static. The robot maintains a `_path_cache` dict keyed on `(src.name, dst.name)`. The cache is **only invalidated** when `add_obstacle()` is called, at which point all cached segments are discarded and re-computed lazily on the next `_get_path()` call.

This design ensures:
- Zero redundant computation in the common (static environment) case.
- Correct re-routing the moment a new obstacle is detected.

---

## 4. Obstacle coordinate space

A subtle bug in naive implementations is storing obstacle coordinates in one space (world) but checking them against cells in another (grid). This project resolves the ambiguity clearly:

- **Waypoints** — world-space [0, 100].
- **Obstacles** — world-space [0, 100] (same space as waypoints, easy to reason about).
- **`_build_blocked()`** — converts each obstacle's bounding box from world to grid using `world_to_grid`, then rasterises cell-by-cell. All A\* logic operates exclusively on grid indices.

---

## 5. Dynamic obstacle injection

`add_obstacle()` is safe to call from a background thread (as demonstrated by `--dynamic`). It appends to the obstacle list, rebuilds the blocked-cell set, and clears the path cache — all in the calling thread. Because Python's GIL serialises the attribute writes, no explicit lock is needed for this demo. A production ROS 2 node would use a `threading.Lock` around the cache and blocked-set updates.

---

## 6. Patrol log design

Each waypoint arrival writes one CSV row immediately via `_append_log_row()` (append mode). This means the log is complete even if the process is killed mid-patrol. The final entry for each cycle always has `status = "RETURNED"` (the robot closing the loop back to BASE), making it easy to split the CSV into per-cycle segments in post-processing.

---

## 7. Relationship to ROS 2 Nav2

This simulation is a self-contained Python stand-in for a ROS 2 navigation stack. The conceptual mapping is:

| This simulation | ROS 2 Nav2 equivalent |
|---|---|
| `PatrolRobot.run()` | A `BehaviorTree` or mission node calling `NavigateToPose` actions |
| `a_star()` on a 50×50 grid | `NavfnPlanner` or `SmacPlanner` global planner on a `nav_msgs/OccupancyGrid` |
| `add_obstacle()` | Costmap update from a `sensor_msgs/LaserScan` or depth camera |
| CSV log | A ROS 2 node publishing `geometry_msgs/PoseStamped` to a logging topic |
| `Obstacle.x/y/width/height` | Inflated obstacles in the local/global costmap |

To extend this project into a real ROS 2 node, replace `_travel_to()` with an `ActionClient` sending `NavigateToPose` goals and subscribe to `/map` updates to trigger `add_obstacle()`.
