"""Векторизованный стохастический симулятор информационных каскадов (SIR / IC)."""

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import scipy.sparse as sp


@dataclass
class SimulationResult:
    """Результат батч-симуляции каскадов."""

    cascade_sizes: np.ndarray  # (B,) — число заражённых вершин в каждом прогоне
    cascade_fractions: np.ndarray  # (B,) — доля заражённых вершин (size / N)
    steps_taken: int  # число выполненных шагов до затухания
    history_infected: Optional[np.ndarray] = None  # (T, B) — динамика |I_t| по шагам


def simulate_sir_batch(
    adj: sp.csr_matrix,
    initial_infected: np.ndarray,
    beta: float = 0.15,
    gamma: float = 1.0,
    blocked_mask: Optional[np.ndarray] = None,
    max_steps: int = 200,
    record_history: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> SimulationResult:
    """Выполняет B параллельных стохастических прогонов дискретной модели SIR.

    Частный случай gamma = 1.0 математически эквивалентен Independent Cascade (IC)
    с вероятностью активации ребра p = beta.

    Args:
        adj: разреженная матрица смежности A формы (N, N) в формате CSR.
        initial_infected: булева матрица формы (N, B), где [i, b] = True,
            если вершина i изначально заражена в прогоне b.
        beta: вероятность передачи сигнала по одному ребру за шаг (0 <= beta <= 1).
        gamma: вероятность перехода I -> R за шаг (0 < gamma <= 1).
            При gamma = 1.0 получаем модель Independent Cascade.
        blocked_mask: булев вектор формы (N,), где True — заблокированная (удалённая)
            вершина, которая не может заразиться и не передаёт сигнал.
        max_steps: максимальное число шагов симуляции.
        record_history: сохранять ли число активных вершин |I_t| на каждом шаге.
        rng: генератор случайных чисел NumPy.

    Returns:
        SimulationResult с размерами каскадов для всех B прогонов.
    """
    if rng is None:
        rng = np.random.default_rng()

    n = adj.shape[0]
    if initial_infected.ndim == 1:
        infected = initial_infected[:, None].astype(bool, copy=True)
    else:
        infected = initial_infected.astype(bool, copy=True)

    batch_size = infected.shape[1]

    # Изначально все вершины восприимчивы (S), кроме заражённых и заблокированных
    susceptible = np.ones((n, batch_size), dtype=bool)
    if blocked_mask is not None:
        blocked = np.asarray(blocked_mask, dtype=bool)
        susceptible[blocked, :] = False
        infected[blocked, :] = False

    susceptible &= ~infected
    ever_infected = infected.copy()

    history: list[np.ndarray] = []
    if record_history:
        history.append(infected.sum(axis=0))

    # Предвычисляем log(1 - beta) для быстрой и численно устойчивой формулы:
    # p_i = 1 - (1 - beta)^{k_i}
    one_minus_beta = 1.0 - beta
    steps = 0

    for step in range(1, max_steps + 1):
        if not np.any(infected):
            break

        # 1. Линейный оператор распространения: K = A @ X_infected
        #    K[i, b] — число заражённых соседей вершины i в прогоне b.
        infected_counts = adj @ infected.astype(np.float32)

        # 2. Вероятность заражения хотя бы от одного соседа:
        #    P(S -> I) = 1 - (1 - beta)^k
        #    Оптимизация: считаем только там, где вершина восприимчива и k > 0.
        candidates = susceptible & (infected_counts > 0)
        newly_infected = np.zeros_like(infected)

        if np.any(candidates):
            k_vals = infected_counts[candidates]
            if beta >= 1.0:
                probs = np.ones_like(k_vals, dtype=np.float32)
            elif beta <= 0.0:
                probs = np.zeros_like(k_vals, dtype=np.float32)
            else:
                probs = 1.0 - np.power(one_minus_beta, k_vals)

            rand_vals = rng.random(size=probs.shape, dtype=np.float32)
            newly_infected[candidates] = rand_vals < probs

        # 3. Выздоровление / деактивация текущих заражённых (I -> R)
        if gamma >= 1.0:
            # Independent Cascade: все текущие заражённые становятся R за 1 шаг
            still_infected = np.zeros_like(infected)
        else:
            recover_draw = rng.random(size=infected.shape, dtype=np.float32)
            still_infected = infected & (recover_draw >= gamma)

        # 4. Обновление состояний
        infected = still_infected | newly_infected
        susceptible &= ~newly_infected
        ever_infected |= newly_infected

        steps = step
        if record_history:
            history.append(infected.sum(axis=0))

    cascade_sizes = ever_infected.sum(axis=0).astype(np.float32)
    cascade_fractions = cascade_sizes / float(n)
    history_arr = np.stack(history, axis=0) if record_history else None

    return SimulationResult(
        cascade_sizes=cascade_sizes,
        cascade_fractions=cascade_fractions,
        steps_taken=steps,
        history_infected=history_arr,
    )


def estimate_node_criticality(
    adj: sp.csr_matrix,
    beta: float = 0.15,
    gamma: float = 1.0,
    num_trials: int = 50,
    batch_size: int = 256,
    seed: int = 42,
) -> np.ndarray:
    """Оценивает индекс критичности каждой вершины v in {0..N-1}.

    Критичность c_v = E[|Cascade(v)| / N] — ожидаемая доля заражённой сети,
    если каскад стартует ровно из вершины v. Вычисляется методом Монте-Карло
    батчами по `batch_size` параллельных симуляций.

    Returns:
        Вектор критичности формы (N,) со значениями в [0, 1].
    """
    rng = np.random.default_rng(seed)
    n = adj.shape[0]

    # Для каждой вершины v запланировано num_trials запусков
    node_ids = np.repeat(np.arange(n, dtype=np.int64), num_trials)
    total_runs = node_ids.shape[0]
    all_fractions = np.empty(total_runs, dtype=np.float32)

    for start in range(0, total_runs, batch_size):
        end = min(start + batch_size, total_runs)
        current_nodes = node_ids[start:end]
        b = current_nodes.shape[0]

        init_infected = np.zeros((n, b), dtype=bool)
        init_infected[current_nodes, np.arange(b)] = True

        res = simulate_sir_batch(
            adj=adj,
            initial_infected=init_infected,
            beta=beta,
            gamma=gamma,
            rng=rng,
        )
        all_fractions[start:end] = res.cascade_fractions

    # Усредняем по num_trials для каждой вершины
    return all_fractions.reshape(n, num_trials).mean(axis=1)


def evaluate_suppression(
    adj: sp.csr_matrix,
    blocked_nodes: Sequence[int] | np.ndarray,
    beta: float = 0.15,
    gamma: float = 1.0,
    num_runs: int = 500,
    num_seeds: int = 1,
    batch_size: int = 256,
    seed: int = 42,
) -> tuple[float, float]:
    """Оценивает средний размер каскада после блокировки заданных вершин.

    В каждом из `num_runs` прогонов случайно выбираются `num_seeds` стартовых
    вершин среди незаблокированных (чтобы честно мерить распространение в
    оставшейся сети) и запускается каскад.

    Returns:
        (mean_fraction, std_fraction) — среднее и стандартное отклонение доли
        заражённых вершин сети.
    """
    rng = np.random.default_rng(seed)
    n = adj.shape[0]

    blocked_mask = np.zeros(n, dtype=bool)
    if len(blocked_nodes) > 0:
        blocked_mask[np.asarray(blocked_nodes, dtype=np.int64)] = True

    active_nodes = np.flatnonzero(~blocked_mask)
    if active_nodes.size == 0:
        return 0.0, 0.0

    k_seeds = min(num_seeds, active_nodes.size)
    all_fractions = np.empty(num_runs, dtype=np.float32)

    for start in range(0, num_runs, batch_size):
        end = min(start + batch_size, num_runs)
        b = end - start

        init_infected = np.zeros((n, b), dtype=bool)
        for col in range(b):
            chosen = rng.choice(active_nodes, size=k_seeds, replace=False)
            init_infected[chosen, col] = True

        res = simulate_sir_batch(
            adj=adj,
            initial_infected=init_infected,
            beta=beta,
            gamma=gamma,
            blocked_mask=blocked_mask,
            rng=rng,
        )
        all_fractions[start:end] = res.cascade_fractions

    return float(all_fractions.mean()), float(all_fractions.std())
