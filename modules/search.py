from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SearchConfig:
    target_low: float
    target_high: float
    step_size: float = 1.0
    offset_limit: int = 12
    deviation_weight: float = 0.15
    target_weight: float = 1.0
    turn_weight: float = 0.05
    uncertainty_weight: float = 0.30


def _target_penalty(value: float, low: float, high: float) -> float:
    if value < low:
        return low - value
    if value > high:
        return value - high
    return 0.0


def _action_from_adjusted_tvt(value: float, low: float, high: float) -> str:
    if value < low:
        return "STEER_DOWN"
    if value > high:
        return "STEER_UP"
    return "HOLD"


def astar_steering_path(
    pred_tvt: pd.Series | np.ndarray,
    config: SearchConfig,
    uncertainty: pd.Series | np.ndarray | None = None,
    max_nodes: int = 250_000,
) -> pd.DataFrame:
    """A* search over small TVT corrections to produce a smooth steering path.

    State: (row index, offset index)
    Action: decrease/keep/increase offset by one step
    Goal: reach the final row while staying close to the target zone
    Cost: target-zone violation + correction size + steering smoothness + uncertainty
    Heuristic: optimistic zero lower bound, so the search is equivalent to Dijkstra
               but still exposes the AI-search formulation clearly.
    """
    pred = np.asarray(pred_tvt, dtype=float)
    n = len(pred)
    if n == 0:
        return pd.DataFrame(columns=["row", "pred_tvt", "adjusted_tvt", "offset", "action", "path_cost"])
    unc = np.zeros(n, dtype=float) if uncertainty is None else np.nan_to_num(np.asarray(uncertainty, dtype=float), nan=0.0)
    offsets = list(range(-config.offset_limit, config.offset_limit + 1))
    offset_set = set(offsets)

    def local_cost(i: int, offset: int, prev_offset: int | None) -> float:
        adjusted = pred[i] + offset * config.step_size
        target_cost = config.target_weight * _target_penalty(adjusted, config.target_low, config.target_high)
        deviation_cost = config.deviation_weight * abs(offset) * config.step_size
        turn_cost = 0.0 if prev_offset is None else config.turn_weight * abs(offset - prev_offset)
        uncertainty_cost = config.uncertainty_weight * float(unc[i])
        return target_cost + deviation_cost + turn_cost + uncertainty_cost

    start = (0, 0)
    pq: list[tuple[float, float, tuple[int, int]]] = []
    g_score: dict[tuple[int, int], float] = {start: local_cost(0, 0, None)}
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    heapq.heappush(pq, (g_score[start], 0.0, start))
    visited = 0
    best_goal: tuple[int, int] | None = None

    while pq and visited < max_nodes:
        _, _, state = heapq.heappop(pq)
        i, offset = state
        visited += 1
        if i == n - 1:
            best_goal = state
            break
        for delta in (-1, 0, 1):
            next_offset = offset + delta
            if next_offset not in offset_set:
                continue
            next_state = (i + 1, next_offset)
            tentative = g_score[state] + local_cost(i + 1, next_offset, offset)
            if tentative < g_score.get(next_state, float("inf")):
                g_score[next_state] = tentative
                parent[next_state] = state
                heuristic = 0.0
                heapq.heappush(pq, (tentative + heuristic, tentative, next_state))

    if best_goal is None:
        # Fall back to the best state on the last reachable row.
        candidates = [state for state in g_score if state[0] == max(i for i, _ in g_score)]
        best_goal = min(candidates, key=lambda s: g_score[s])

    path: list[tuple[int, int]] = []
    state = best_goal
    while True:
        path.append(state)
        if state == start:
            break
        state = parent[state]
    path.reverse()

    rows = []
    for i, offset in path:
        adjusted = pred[i] + offset * config.step_size
        rows.append(
            {
                "row": i,
                "pred_tvt": pred[i],
                "adjusted_tvt": adjusted,
                "offset": offset,
                "action": _action_from_adjusted_tvt(adjusted, config.target_low, config.target_high),
                "path_cost": g_score[(i, offset)],
            }
        )
    return pd.DataFrame(rows)


def summarize_actions(path: pd.DataFrame) -> pd.DataFrame:
    if path.empty or "action" not in path.columns:
        return pd.DataFrame(columns=["action", "count", "pct"])
    counts = path["action"].value_counts().rename_axis("action").reset_index(name="count")
    counts["pct"] = counts["count"] / counts["count"].sum() * 100
    return counts
