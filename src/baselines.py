"""Классические математические методы центральности для подавления каскадов."""

import time
from typing import Dict, Optional, Tuple

import networkx as nx
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import ArpackNoConvergence, eigsh


def compute_random_scores(n: int, seed: int = 42) -> np.ndarray:
    """Случайное ранжирование вершин (нижняя граница / baseline)."""
    rng = np.random.default_rng(seed)
    return rng.random(n, dtype=np.float64)


def compute_degree_scores(adj: sp.csr_matrix) -> np.ndarray:
    """Degree Centrality: d = A @ 1 (число непосредственных соседей)."""
    return np.asarray(adj.sum(axis=1), dtype=np.float64).ravel()


def compute_eigenvector_scores(
    adj: sp.csr_matrix,
    max_iter: int = 200,
    tol: float = 1e-8,
) -> np.ndarray:
    """Eigenvector Centrality: главный собственный вектор A v = lambda_max v.

    По теореме Перрона–Фробениуса для связного графа с неотрицательной
    матрицей A существует собственный вектор с неотрицательными координатами,
    соответствующий наибольшему собственному значению lambda_max.
    """
    n = adj.shape[0]
    if n == 0:
        return np.array([], dtype=np.float64)
    if n <= 2:
        return compute_degree_scores(adj)

    adj_f = adj.astype(np.float64)
    try:
        _, vecs = eigsh(adj_f, k=1, which="LA")
        v = vecs[:, 0]
        if np.sum(v) < 0:
            v = -v
        v = np.maximum(v, 0.0)
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else np.ones(n, dtype=np.float64) / np.sqrt(n)
    except ArpackNoConvergence:
        # Резервный степенной метод (power iteration): v_{k+1} = A v_k / ||A v_k||
        v = np.ones(n, dtype=np.float64) / np.sqrt(n)
        for _ in range(max_iter):
            v_next = np.asarray(adj_f @ v).ravel()
            norm = np.linalg.norm(v_next)
            if norm == 0:
                break
            v_next /= norm
            if np.linalg.norm(v_next - v) < tol:
                v = v_next
                break
            v = v_next
        return np.abs(v)


def compute_pagerank_scores(
    adj: sp.csr_matrix,
    alpha: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-8,
) -> np.ndarray:
    """PageRank через степенные итерации над разреженной стохастической матрицей:
        r^{(t+1)} = alpha * A^T D^{-1} r^{(t)} + (1 - alpha) / N * 1
    """
    n = adj.shape[0]
    if n == 0:
        return np.array([], dtype=np.float64)

    adj_t = adj.T.tocsr().astype(np.float64)
    out_deg = np.asarray(adj.sum(axis=1), dtype=np.float64).ravel()
    dangling = out_deg == 0
    safe_deg = np.where(dangling, 1.0, out_deg)

    r = np.full(n, 1.0 / n, dtype=np.float64)
    teleport = (1.0 - alpha) / n

    for _ in range(max_iter):
        dangling_mass = r[dangling].sum() if np.any(dangling) else 0.0
        r_next = alpha * (adj_t @ (r / safe_deg) + dangling_mass / n) + teleport
        if np.linalg.norm(r_next - r, ord=1) < tol:
            r = r_next
            break
        r = r_next

    return r


def compute_betweenness_scores(
    graph: nx.Graph,
    approx_k: Optional[int] = None,
    seed: int = 42,
) -> np.ndarray:
    """Betweenness Centrality (алгоритм Брандеса).

    Измеряет долю кратчайших путей между всеми парами вершин, проходящих
    через вершину v. Для графов > 1500 вершин по умолчанию используется
    аппроксимация по 300 случайным истокам, чтобы расчёт оставался быстрым на CPU.
    """
    n = graph.number_of_nodes()
    k = approx_k
    if k is None and n > 1500:
        k = 300

    bc = nx.betweenness_centrality(graph, k=k, normalized=True, seed=seed)
    nodes_sorted = sorted(graph.nodes())
    return np.array([bc[u] for u in nodes_sorted], dtype=np.float64)


def select_top_k_nodes(scores: np.ndarray, budget_frac: float) -> np.ndarray:
    """Возвращает индексы топ-k вершин для блокировки при доле бюджета budget_frac."""
    n = len(scores)
    if budget_frac <= 0.0 or n == 0:
        return np.array([], dtype=np.int64)
    k = max(1, min(n, int(round(n * budget_frac))))
    # Сортируем по убыванию оценки
    return np.argsort(scores)[-k:][::-1].astype(np.int64)


def compute_all_baselines(
    graph: nx.Graph,
    adj: sp.csr_matrix,
    seed: int = 42,
    betweenness_approx_k: Optional[int] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """Вычисляет все классические методы и замеряет время работы каждого (в мс)."""
    n = adj.shape[0]
    scores: Dict[str, np.ndarray] = {}
    runtimes_ms: Dict[str, float] = {}

    methods = [
        ("Random", lambda: compute_random_scores(n, seed=seed)),
        ("Degree", lambda: compute_degree_scores(adj)),
        ("Eigenvector", lambda: compute_eigenvector_scores(adj)),
        ("PageRank", lambda: compute_pagerank_scores(adj)),
        (
            "Betweenness",
            lambda: compute_betweenness_scores(graph, approx_k=betweenness_approx_k, seed=seed),
        ),
    ]

    for name, fn in methods:
        t0 = time.perf_counter()
        scores[name] = fn()
        runtimes_ms[name] = (time.perf_counter() - t0) * 1000.0

    return scores, runtimes_ms
