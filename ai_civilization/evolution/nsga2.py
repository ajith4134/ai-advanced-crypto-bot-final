"""
NSGA-II Multi-Objective Evolution

Replaces the single-objective fitness score (Sharpe × WinRate × penalties)
with Pareto-ranked multi-objective optimization across 3 objectives:

  Objective 1: maximize Sharpe ratio       (higher = better)
  Objective 2: maximize Win Rate           (higher = better)
  Objective 3: minimize Max Drawdown       (lower = better, so we negate: higher = better)

Algorithm (Deb et al. 2002):
  1. Non-dominated sort: partition population into Pareto fronts F1, F2, F3...
     Front F1 = no individual dominates any F1 member on ALL 3 objectives.
     Front F2 = dominated only by F1 members. Etc.

  2. Crowding distance within each front: measure how isolated each individual
     is in objective space. High crowding distance = unique solution (preferred).

  3. Selection criterion: rank by (front_rank ASC, crowding_distance DESC).
     Lower front_rank always wins; ties broken by crowding distance (diversity).

Promotion gate change:
  Only Pareto rank 1 (non-dominated) genomes are eligible for promotion.
  Rank 2+ genomes continue in sandbox until they reach rank 1.

Usage:
    from ai_civilization.evolution.nsga2 import nsga2_rank

    objectives = {gid: {"sharpe": s, "win_rate": w, "max_drawdown": d}
                  for gid, (s, w, d) in results.items()}
    ranked = nsga2_rank(objectives)
    # ranked: list of (genome_id, pareto_rank, crowding_distance)
    # ranked[0] = best genome (rank 1, highest crowding distance among rank 1)
"""
from typing import Dict, List, Tuple
import numpy as np


def _dominates(a: dict, b: dict) -> bool:
    """
    Returns True if individual `a` Pareto-dominates individual `b`.
    `a` dominates `b` iff `a` is at least as good on ALL objectives
    and strictly better on at least ONE objective.
    All objectives are expressed as "higher = better".
    """
    at_least_as_good = (
        a["sharpe"]         >= b["sharpe"]         and
        a["win_rate"]       >= b["win_rate"]        and
        a["neg_drawdown"]   >= b["neg_drawdown"]
    )
    strictly_better = (
        a["sharpe"]         >  b["sharpe"]          or
        a["win_rate"]       >  b["win_rate"]         or
        a["neg_drawdown"]   >  b["neg_drawdown"]
    )
    return at_least_as_good and strictly_better


def _non_dominated_sort(ids: List[str],
                         obj: Dict[str, dict]) -> List[List[str]]:
    """
    Returns a list of Pareto fronts, each front being a list of genome_ids.
    Front 0 = non-dominated (best), Front 1 = dominated only by front 0, etc.
    """
    domination_count: Dict[str, int]        = {i: 0     for i in ids}
    dominated_set:    Dict[str, List[str]]  = {i: []    for i in ids}
    fronts: List[List[str]]                 = [[]]

    for i in ids:
        for j in ids:
            if i == j:
                continue
            if _dominates(obj[i], obj[j]):
                dominated_set[i].append(j)
            elif _dominates(obj[j], obj[i]):
                domination_count[i] += 1

        if domination_count[i] == 0:
            fronts[0].append(i)

    current = 0
    while fronts[current]:
        next_front: List[str] = []
        for i in fronts[current]:
            for j in dominated_set[i]:
                domination_count[j] -= 1
                if domination_count[j] == 0:
                    next_front.append(j)
        current += 1
        fronts.append(next_front)

    return [f for f in fronts if f]   # remove empty trailing front


def _crowding_distance(front: List[str], obj: Dict[str, dict]) -> Dict[str, float]:
    """
    Compute crowding distance for each individual in a front.
    High distance = isolated = diverse = preferred.
    """
    dist: Dict[str, float] = {i: 0.0 for i in front}
    n = len(front)
    if n <= 2:
        for i in front:
            dist[i] = float("inf")
        return dist

    for key in ("sharpe", "win_rate", "neg_drawdown"):
        sorted_front = sorted(front, key=lambda i: obj[i][key])
        obj_min = obj[sorted_front[0]][key]
        obj_max = obj[sorted_front[-1]][key]
        obj_range = obj_max - obj_min or 1.0

        # Boundary individuals get infinite distance
        dist[sorted_front[0]]  = float("inf")
        dist[sorted_front[-1]] = float("inf")

        for k in range(1, n - 1):
            dist[sorted_front[k]] += (
                (obj[sorted_front[k + 1]][key] - obj[sorted_front[k - 1]][key])
                / obj_range
            )

    return dist


def nsga2_rank(
    objectives: Dict[str, Dict[str, float]],
) -> List[Tuple[str, int, float]]:
    """
    Rank a population using NSGA-II.

    Parameters
    ----------
    objectives : dict
        {genome_id: {"sharpe": float, "win_rate": float, "max_drawdown": float}}
        max_drawdown should be a POSITIVE fraction (e.g. 0.15 = 15% drawdown).
        It is negated internally so higher = better.

    Returns
    -------
    list of (genome_id, pareto_rank, crowding_distance)
        Sorted best-first: rank 1 before rank 2, ties broken by crowding distance.
    """
    if not objectives:
        return []

    # Normalise max_drawdown: negate so "higher = better" like the others
    obj = {
        gid: {
            "sharpe":       float(v.get("sharpe",       0.0)),
            "win_rate":     float(v.get("win_rate",     0.0)),
            "neg_drawdown": -abs(float(v.get("max_drawdown", 0.0))),
        }
        for gid, v in objectives.items()
    }

    ids = list(obj.keys())
    fronts = _non_dominated_sort(ids, obj)

    result: List[Tuple[str, int, float]] = []
    for rank, front in enumerate(fronts, start=1):
        crowd = _crowding_distance(front, obj)
        for gid in front:
            result.append((gid, rank, crowd[gid]))

    # Sort: rank ascending, crowding distance descending (ties → more diverse first)
    result.sort(key=lambda x: (x[1], -x[2]))
    return result


def is_pareto_rank1(genome_id: str,
                    objectives: Dict[str, Dict[str, float]]) -> bool:
    """Convenience check: is this genome in the non-dominated front?"""
    ranked = nsga2_rank(objectives)
    for gid, rank, _ in ranked:
        if gid == genome_id:
            return rank == 1
    return False
