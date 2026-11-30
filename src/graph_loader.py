"""Загрузка графов (SNAP / синтетические) и подготовка матричных представлений."""

from pathlib import Path
from typing import Tuple

import networkx as nx
import numpy as np
import scipy.sparse as sp


def load_snap_edgelist(path: str | Path, directed: bool = False) -> nx.Graph:
    """Загружает граф из файла формата edge list (например, Stanford SNAP).

    В SNAP-файлах строки с '#' — комментарии, далее пары вершин `u v`.
    Вершины перенумеровываются в 0..N-1 для компактной матричной индексации.
    """
    create_using = nx.DiGraph if directed else nx.Graph
    graph = nx.read_edgelist(
        str(path),
        comments="#",
        nodetype=int,
        create_using=create_using,
    )
    graph.remove_edges_from(nx.selfloop_edges(graph))
    return nx.convert_node_labels_to_integers(graph, ordering="sorted")


def generate_barabasi_albert(n: int = 1000, m: int = 3, seed: int = 42) -> nx.Graph:
    """Генерирует безмасштабный граф Барабаши–Альберта (степенной закон степеней).

    Хорошо моделирует реальные социальные сети с выраженными хабами.
    """
    return nx.barabasi_albert_graph(n=n, m=m, seed=seed)


def graph_to_sparse_adj(graph: nx.Graph, dtype: np.dtype = np.float32) -> sp.csr_matrix:
    """Преобразует граф NetworkX в разреженную матрицу смежности A (CSR)."""
    adj = nx.to_scipy_sparse_array(graph, nodelist=sorted(graph.nodes()), dtype=dtype, format="csr")
    return sp.csr_matrix(adj)


def compute_normalized_laplacian(adj: sp.csr_matrix) -> sp.csr_matrix:
    """Вычисляет симметрично нормированный лапласиан графа:
        L_sym = I - D^{-1/2} A D^{-1/2}

    Изолированные вершины (d_i = 0) обрабатываются безопасно (d_i^{-1/2} = 0).
    """
    n = adj.shape[0]
    degrees = np.asarray(adj.sum(axis=1)).ravel()
    inv_sqrt_deg = np.zeros_like(degrees, dtype=adj.dtype)
    nonzero = degrees > 0
    inv_sqrt_deg[nonzero] = np.power(degrees[nonzero], -0.5)

    d_inv_sqrt = sp.diags(inv_sqrt_deg, format="csr")
    identity = sp.eye(n, dtype=adj.dtype, format="csr")
    return identity - (d_inv_sqrt @ adj @ d_inv_sqrt)


def load_graph_matrices(
    source: str = "ba",
    path: str | Path | None = None,
    n: int = 1000,
    m: int = 3,
    seed: int = 42,
) -> Tuple[nx.Graph, sp.csr_matrix, sp.csr_matrix]:
    """Удобная точка входа: возвращает (G, A, L_sym)."""
    if source == "snap":
        if path is None:
            raise ValueError("Для source='snap' необходимо указать path к файлу edge list.")
        graph = load_snap_edgelist(path)
    elif source == "ba":
        graph = generate_barabasi_albert(n=n, m=m, seed=seed)
    elif source == "karate":
        graph = nx.karate_club_graph()
    else:
        raise ValueError(f"Неизвестный источник графа: {source}")

    adj = graph_to_sparse_adj(graph)
    laplacian = compute_normalized_laplacian(adj)
    return graph, adj, laplacian
