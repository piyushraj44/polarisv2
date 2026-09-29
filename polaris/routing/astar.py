"""Deterministic 8-connected A* over the cost grid.

NetworkX is deliberately not used. The domain is a regular 332x316 lattice;
materialising it as a 105 000-node graph object costs memory and time for no
benefit, and makes deterministic tie-breaking harder to guarantee. A plain
NumPy cost array with `heapq` is faster, smaller, and exactly reproducible.

Determinism matters here. The same request must always return the same route,
because a decision-support tool that silently returns a different answer on a
re-run cannot be trusted or audited. Ties in the priority queue are broken by
`(f, h, row, col)`, which is a total order, so the result never depends on
heap insertion order or dictionary iteration.

Admissibility. Edge cost is `segment_km * mean(density at both endpoints)` and
the heuristic is `great_circle_km_to_goal * min_density`. Since no edge can
ever cost less than `min_density` per kilometre and the great-circle distance
is a lower bound on remaining path length, the heuristic never overestimates.
A* with an admissible heuristic returns the optimal path.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np

from polaris.config import settings
from polaris.grid import MasterGrid, get_grid, haversine_km
from polaris.logging_conf import get_logger
from polaris.routing.ice_cost import CostGrid

log = get_logger(__name__)

# 8-connected neighbourhood, ordered so the search is reproducible.
NEIGHBOURS: tuple[tuple[int, int], ...] = (
    (-1, 0), (1, 0), (0, -1), (0, 1),
    (-1, -1), (-1, 1), (1, -1), (1, 1),
)


class NoRouteFound(RuntimeError):
    """Raised when no navigable path exists between the endpoints."""


@dataclass
class SearchResult:
    cells: list[tuple[int, int]]
    total_cost: float
    expansions: int
    reached_goal: bool


def _cell_distances(grid: MasterGrid) -> dict[tuple[int, int], float]:
    """PROJECTED length of each of the 8 possible steps, in km.

    These are map lengths, not ground lengths. `_ground_ratio` converts them;
    see there for why that conversion is not optional.
    """
    straight = grid.cell_size_m / 1000.0
    diagonal = straight * float(np.sqrt(2.0))
    return {d: (straight if 0 in d else diagonal) for d in NEIGHBOURS}


_GROUND_RATIO: np.ndarray | None = None


def _ground_ratio(grid: MasterGrid) -> np.ndarray:
    """Ground kilometres per projected kilometre, per cell.

    EPSG:3412 is true to scale only at 70 S. This comment used to say the
    variation across the routing band was "a few percent", and the search
    charged every step its projected 25 km on that basis. Measured, it is
    not a few percent: one projected cell is 21.7 km of real sea at 40-45 S,
    24.9 km at 70 S and 25.6 km near the pole, a 16% spread. Charging the
    projected length therefore overcharged the open ocean in the gateway
    band by 8-13% per real kilometre against coastal water, and every route
    was pulled poleward - towards the ice - by an error in the units.

    The projection is conformal, so at any point the scale is the same in
    every direction and a single ratio per cell is exact to first order. It
    is measured here from the grid's own geometry rather than from a
    closed-form scale factor, so it cannot disagree with the geodesic
    distances `score_route` reports.
    """
    global _GROUND_RATIO
    if _GROUND_RATIO is not None and _GROUND_RATIO.shape == grid.shape:
        return _GROUND_RATIO
    lat, lon = grid.lat_lon
    step_km = grid.cell_size_m / 1000.0
    east = haversine_km(lon[:, :-1], lat[:, :-1], lon[:, 1:], lat[:, 1:])
    ratio = np.empty(grid.shape, dtype=np.float64)
    ratio[:, :-1] = east / step_km
    ratio[:, -1] = ratio[:, -2]
    _GROUND_RATIO = ratio
    return ratio


def find_path(
    cost: CostGrid,
    start: tuple[int, int],
    goal: tuple[int, int],
    max_expansions: int | None = None,
    edge_penalty: np.ndarray | None = None,
) -> SearchResult:
    """A* from `start` to `goal`, both as (row, col). Returns the cell path.

    `edge_penalty` is an optional additive per-cell cost used to diversify
    alternative routes; it must be non-negative so the heuristic stays
    admissible.
    """
    grid = get_grid()
    ny, nx = cost.density.shape
    max_expansions = max_expansions or settings.max_astar_expansions

    for name, cell in (("start", start), ("goal", goal)):
        if not grid.in_bounds(*cell):
            raise NoRouteFound(f"{name} cell {cell} is outside the grid")
        if cost.blocked[cell]:
            raise NoRouteFound(
                f"{name} cell {cell} is not navigable for this vessel "
                f"(SIC={cost.sic[cell]:.2f})"
            )

    density = cost.density
    if edge_penalty is not None:
        density = density + np.where(np.isfinite(density), edge_penalty, 0.0)

    lat, lon = grid.lat_lon
    goal_lat = float(lat[goal])
    goal_lon = float(lon[goal])
    # The heuristic is a true geodesic, while edge costs sample the ground
    # ratio at cell centres. Along a curved path the two can differ in the
    # sixth significant figure, which is enough for a raw geodesic to
    # overestimate and cost A* its optimality. A 0.5% margin makes it
    # strictly admissible for a negligible increase in expansions.
    scale = cost.min_density * 0.995
    steps = _cell_distances(grid)

    # ---------------------------------------------------------------- setup
    # The inner loop runs a few hundred thousand times, and numpy is the wrong
    # tool at that granularity: every `density[r, c]` builds a 0-d array and
    # every scalar `np.isfinite` costs more than the arithmetic it guards. So
    # the hot path works on flat Python lists, which index in roughly a tenth
    # of the time. The arrays above are still the source of truth; these are
    # views of them flattened once.
    #
    # The heuristic is the other half. It used to call the vectorised
    # `haversine_km` once per pushed node, which dominated the profile. The
    # goal never moves, so the whole field is computed in ONE vectorised pass
    # here and then simply looked up.
    h_grid = haversine_km(lon, lat, goal_lon, goal_lat) * scale
    h_flat = h_grid.ravel().tolist()
    # Cost per GROUND kilometre. The edge cost below multiplies a projected
    # step length by these, so folding the ratio in here makes every step
    # cost (ground km) x (cost density), which is what the heuristic - a
    # geodesic distance times the cheapest density - assumes. Blocked cells
    # stay infinite.
    d_flat = (density * _ground_ratio(grid)).ravel().tolist()

    n_cells = ny * nx
    g_flat = [float("inf")] * n_cells
    parent = [-1] * n_cells
    closed_flat = bytearray(n_cells)

    start_i = start[0] * nx + start[1]
    goal_i = goal[0] * nx + goal[1]
    g_flat[start_i] = 0.0

    # Neighbour offsets as flat index deltas, paired with their step length.
    # Order is preserved from NEIGHBOURS so the search stays reproducible.
    neigh = [(dr, dc, dr * nx + dc, steps[(dr, dc)]) for dr, dc in NEIGHBOURS]

    inf = float("inf")
    h0 = h_flat[start_i]
    open_heap: list[tuple[float, float, int, int]] = [(h0, h0, start[0], start[1])]
    expansions = 0
    heappush, heappop = heapq.heappush, heapq.heappop

    while open_heap:
        _, _, r, c = heappop(open_heap)
        i = r * nx + c
        if closed_flat[i]:
            continue
        closed_flat[i] = 1
        expansions += 1

        if i == goal_i:
            return SearchResult(_reconstruct_flat(parent, start_i, goal_i, nx),
                                g_flat[goal_i], expansions, True)
        if expansions > max_expansions:
            log.warning("A* hit the expansion cap (%d)", max_expansions)
            break

        here = d_flat[i]
        gi = g_flat[i]
        for dr, dc, di, step in neigh:
            nr = r + dr
            if nr < 0 or nr >= ny:
                continue
            nc = c + dc
            if nc < 0 or nc >= nx:
                continue
            j = i + di
            if closed_flat[j]:
                continue
            there = d_flat[j]
            if there == inf:
                continue
            # Diagonal steps may not cut a land corner.
            if dr and dc and (d_flat[r * nx + nc] == inf
                              or d_flat[nr * nx + c] == inf):
                continue

            tentative = gi + step * 0.5 * (here + there)
            if tentative < g_flat[j]:
                g_flat[j] = tentative
                parent[j] = i
                h = h_flat[j]
                heappush(open_heap, (tentative + h, h, nr, nc))

    raise NoRouteFound(
        f"No navigable path from {start} to {goal} after {expansions} expansions. "
        "The vessel's ice class may be blocking the corridor."
    )


def _reconstruct_flat(parent: list[int], start_i: int, goal_i: int,
                      nx: int) -> list[tuple[int, int]]:
    """Walk the flat parent chain back to the start, returning (row, col)."""
    path = [goal_i]
    cur = goal_i
    while cur != start_i:
        p = parent[cur]
        if p < 0:
            raise NoRouteFound("Path reconstruction failed; parent chain is broken.")
        cur = p
        path.append(cur)
    path.reverse()
    return [(i // nx, i % nx) for i in path]


def _reconstruct(came_from: np.ndarray, start: tuple[int, int],
                 goal: tuple[int, int]) -> list[tuple[int, int]]:
    path = [goal]
    cur = goal
    while cur != start:
        pr, pc = came_from[cur][0], came_from[cur][1]
        if pr < 0:
            raise NoRouteFound("Path reconstruction failed; parent chain is broken.")
        cur = (int(pr), int(pc))
        path.append(cur)
    path.reverse()
    return path


def simplify_path(
    cells: list[tuple[int, int]], tolerance_cells: float = 0.6
) -> list[tuple[int, int]]:
    """Drop collinear intermediates so the client gets waypoints, not pixels.

    Ramer-Douglas-Peucker in grid space. A 3000 km route is ~120 cells; a
    navigator wants a dozen waypoints, not every one of them.
    """
    if len(cells) < 3:
        return list(cells)

    points = np.asarray(cells, dtype=float)

    def rdp(lo: int, hi: int) -> list[int]:
        if hi <= lo + 1:
            return [lo]
        a, b = points[lo], points[hi]
        ab = b - a
        norm = float(np.hypot(*ab))
        seg = points[lo:hi + 1]
        if norm < 1e-9:
            dist = np.hypot(*(seg - a).T)
        else:
            # Perpendicular distance via the 2-D cross product, written out
            # because np.cross on 2-vectors is deprecated in NumPy 2.
            rel = seg - a
            dist = np.abs(ab[0] * rel[:, 1] - ab[1] * rel[:, 0]) / norm
        k = int(np.argmax(dist))
        if float(dist[k]) <= tolerance_cells:
            return [lo]
        k += lo
        return rdp(lo, k) + rdp(k, hi)

    keep = rdp(0, len(points) - 1) + [len(points) - 1]
    return [cells[i] for i in keep]
