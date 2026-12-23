"""Parallel differential evolution for several independent robust-design tasks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

from .plant import (
    DESIGN_BOUNDS,
    DESIGN_NAMES,
    CostModel,
    ScenarioSet,
    evaluate_designs,
    evaluate_rows,
)
from .weather import build_weather_tables


def mean_lcoh(matrix: np.ndarray) -> np.ndarray:
    """Mean LCOH across the scenario axis."""
    return np.mean(matrix, axis=1)


def cvar_lcoh(matrix: np.ndarray, alpha: float = 0.9) -> np.ndarray:
    """Upper-tail CVaR at level alpha.

    For a finite sample of S scenarios, the worst ``ceil((1-alpha) * S)``
    values are averaged (at least one).
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    m = matrix.shape[1]
    k = max(1, int(np.ceil((1.0 - alpha) * m)))
    ordered = np.sort(matrix, axis=1)
    return np.mean(ordered[:, -k:], axis=1)


@dataclass
class OptimizationTask:
    name: str
    scenarios: ScenarioSet
    objective: Callable[[np.ndarray], np.ndarray]
    cost_model: CostModel | None = None
    minmax_reference: np.ndarray | None = None


@dataclass
class TaskResult:
    name: str
    design: np.ndarray
    physical_design: np.ndarray
    best_cost: float
    history: list[float]
    snapshots: dict[int, np.ndarray] | None = None


def _normalise_population(unit_designs: np.ndarray) -> np.ndarray:
    return DESIGN_BOUNDS[:, 0] + unit_designs * (DESIGN_BOUNDS[:, 1] - DESIGN_BOUNDS[:, 0])


def _task_objective(task: OptimizationTask, matrix: np.ndarray) -> np.ndarray:
    if task.minmax_reference is not None:
        regret = matrix - task.minmax_reference[None, :]
        return np.max(regret, axis=1)
    return task.objective(matrix)


def objective_for_design(task: OptimizationTask, physical_design: np.ndarray) -> float:
    """Evaluate one physical design on the task's scenario set."""
    design = np.asarray(physical_design, dtype=float)
    result = evaluate_designs(design[None, :], task.scenarios, cost_model=task.cost_model)
    matrix = result["lcoh"]
    return float(_task_objective(task, matrix)[0])


def polish_design(
    task: OptimizationTask,
    start_physical: np.ndarray,
    start_cost: float | None = None,
    maxfev: int = 120,
    bounds: np.ndarray | None = None,
) -> tuple[np.ndarray, float, int]:
    """Polish a physical design with bounded Nelder-Mead in normalised coordinates.

    Every criterion uses the same evaluation limit ``maxfev``. The returned
    design is never worse than the starting point.
    """
    box = np.asarray(DESIGN_BOUNDS if bounds is None else bounds, dtype=float)
    lower = box[:, 0]
    span = box[:, 1] - box[:, 0]
    start = np.clip(np.asarray(start_physical, dtype=float), lower, box[:, 1])
    initial_cost = (
        objective_for_design(task, start) if start_cost is None else float(start_cost)
    )
    u0 = np.clip((start - lower) / span, 0.0, 1.0)

    def objective_unit(u: np.ndarray) -> float:
        uc = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
        return objective_for_design(task, lower + uc * span)

    result = minimize(
        objective_unit,
        u0,
        method="Nelder-Mead",
        bounds=[(0.0, 1.0)] * len(span),
        options={
            "maxfev": int(maxfev),
            "xatol": 1e-4,
            "fatol": 1e-10,
            "adaptive": True,
        },
    )
    polished = lower + np.clip(result.x, 0.0, 1.0) * span
    polished_cost = objective_for_design(task, polished)
    if polished_cost <= initial_cost:
        return polished, float(polished_cost), int(result.nfev)
    return start, float(initial_cost), int(result.nfev)


def widen_bounds_for_design(
    physical_design: np.ndarray,
    bounds: np.ndarray | None = None,
    threshold: float = 0.98,
    factor: float = 2.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Double upper bounds whose optimum lies within ``threshold`` of the edge."""
    base = np.asarray(DESIGN_BOUNDS if bounds is None else bounds, dtype=float).copy()
    design = np.asarray(physical_design, dtype=float)
    widened: dict[str, float] = {}
    for j, name in enumerate(DESIGN_NAMES):
        upper = float(base[j, 1])
        if design[j] >= threshold * upper:
            base[j, 1] = upper * factor
            widened[name] = float(base[j, 1])
    return base, widened


def run_de_batch(
    tasks: Sequence[OptimizationTask],
    pop_size: int = 16,
    generations: int = 35,
    seed: int = 0,
    f_min: float = 0.5,
    f_max: float = 1.0,
    crossover: float = 0.9,
    verbose: bool = False,
    snapshot_generations: Sequence[int] = (),
    strategy: str = "current_to_best",
) -> list[TaskResult]:
    """Run independent differential evolution tasks with batched dispatch.

    All tasks use the same population size and number of generations. Every
    generation evaluates all candidate designs of all tasks in one vectorised
    dispatch batch, which amortises Python loop overhead.
    """
    if pop_size < 4 or generations < 1:
        raise ValueError("pop_size >= 4 and generations >= 1 required")
    n_tasks = len(tasks)
    if n_tasks == 0:
        return []
    pv_table, wind_table = build_weather_tables()

    dimensions = DESIGN_BOUNDS.shape[0]
    populations: list[np.ndarray] = []
    costs: list[np.ndarray] = []
    histories: list[list[float]] = [[] for _ in tasks]
    snapshots: list[dict[int, np.ndarray]] = [{} for _ in tasks]
    snapshot_set = set(int(g) for g in snapshot_generations)
    rngs: list[np.random.Generator] = []

    for idx, task in enumerate(tasks):
        task_seed = seed * 1009 + idx * 9173 + 17
        rng = np.random.default_rng(task_seed)
        rngs.append(rng)
        lhs = qmc.LatinHypercube(d=dimensions, seed=task_seed).random(pop_size)
        populations.append(lhs)
        costs.append(np.full(pop_size, np.inf))

    def evaluate_all(pop_list: list[np.ndarray]) -> list[np.ndarray]:
        matrices: list[np.ndarray | None] = [None] * n_tasks
        # Group tasks by cost model so tasks with different penalty prices can
        # be evaluated in the same generation batch.
        groups: dict[int, list[int]] = {}
        for idx, task in enumerate(tasks):
            groups.setdefault(id(task.cost_model), []).append(idx)
        for task_indices in groups.values():
            all_designs = []
            all_factors = {name: [] for name in tasks[task_indices[0]].scenarios.factors}
            all_years = []
            all_codes = []
            task_slices = []
            cursor = 0
            for idx in task_indices:
                task = tasks[idx]
                unit_pop = pop_list[idx]
                s = task.scenarios.n
                physical = _normalise_population(unit_pop)
                designs_flat = np.repeat(physical, s, axis=0)
                repeated = task.scenarios.repeat(pop_size)
                codes = np.tile(task.scenarios.weather_codes(), pop_size)
                all_designs.append(designs_flat)
                for name in all_factors:
                    all_factors[name].append(repeated.factors[name])
                all_years.append(repeated.weather_year)
                all_codes.append(codes)
                count = pop_size * s
                task_slices.append((idx, cursor, cursor + count, s))
                cursor += count
            designs = np.vstack(all_designs)
            factors = {name: np.concatenate(parts) for name, parts in all_factors.items()}
            years = np.concatenate(all_years)
            codes = np.concatenate(all_codes)
            combined = ScenarioSet(
                factors=factors,
                weather_year=years,
                site=tasks[task_indices[0]].scenarios.site,
            )
            result = evaluate_rows(
                designs,
                combined,
                cost_model=tasks[task_indices[0]].cost_model,
                track_balance=False,
                pv_table=pv_table,
                wind_table=wind_table,
                weather_codes=codes,
            )
            for idx, start, stop, s in task_slices:
                matrices[idx] = result["lcoh"][start:stop].reshape(pop_size, s)
        return [m for m in matrices if m is not None]

    matrices = evaluate_all(populations)
    for i, task in enumerate(tasks):
        costs[i] = _task_objective(task, matrices[i])
        histories[i].append(float(np.min(costs[i])))
        if 0 in snapshot_set:
            best_i = int(np.argmin(costs[i]))
            snapshots[i][0] = _normalise_population(populations[i][best_i].copy())

    for gen in range(1, generations):
        trials = []
        for i, (task, pop, cost) in enumerate(zip(tasks, populations, costs)):
            rng = rngs[i]
            best = pop[int(np.argmin(cost))]
            trial_pop = pop.copy()
            for j in range(pop_size):
                idxs = [k for k in range(pop_size) if k != j]
                r1, r2, r3 = rng.choice(idxs, size=3, replace=False)
                f = rng.uniform(f_min, f_max)
                if strategy == "current_to_best":
                    mutant = pop[j] + f * (best - pop[j]) + f * (pop[r1] - pop[r2])
                elif strategy == "rand_1":
                    mutant = pop[r1] + f * (pop[r2] - pop[r3])
                elif strategy == "best_1":
                    mutant = best + f * (pop[r2] - pop[r3])
                else:
                    raise ValueError(f"unknown DE strategy: {strategy}")
                # Bound handling by midpoint reflection/clipping.
                mutant = np.clip(mutant, 0.0, 1.0)
                cross = rng.random(dimensions) < crossover
                jrand = rng.integers(0, dimensions)
                cross[jrand] = True
                trial = np.where(cross, mutant, pop[j])
                trial_pop[j] = trial
            trials.append(trial_pop)
        trial_matrices = evaluate_all(trials)
        for i, task in enumerate(tasks):
            trial_cost = _task_objective(task, trial_matrices[i])
            improved = trial_cost <= costs[i]
            populations[i][improved] = trials[i][improved]
            costs[i][improved] = trial_cost[improved]
            histories[i].append(float(np.min(costs[i])))
            if gen in snapshot_set:
                best_i = int(np.argmin(costs[i]))
                snapshots[i][gen] = _normalise_population(populations[i][best_i].copy())
        if verbose and (gen % 5 == 0 or gen == generations - 1):
            best_now = [min(h[-1] for h in histories)]
            print(f"  generation {gen:3d}/{generations - 1}: best objective {best_now[0]:.5f}")

    results: list[TaskResult] = []
    for i, task in enumerate(tasks):
        best_index = int(np.argmin(costs[i]))
        unit_best = populations[i][best_index].copy()
        physical = _normalise_population(unit_best)
        results.append(
            TaskResult(
                name=task.name,
                design=unit_best,
                physical_design=physical,
                best_cost=float(costs[i][best_index]),
                history=histories[i],
                snapshots=snapshots[i] if snapshots[i] else None,
            )
        )
    return results


def optimize_design(
    task: OptimizationTask,
    pop_size: int = 16,
    generations: int = 35,
    seed: int = 0,
    verbose: bool = False,
) -> TaskResult:
    """Convenience wrapper for a single task."""
    return run_de_batch(
        [task],
        pop_size=pop_size,
        generations=generations,
        seed=seed,
        verbose=verbose,
    )[0]
