"""Автоматическая генерация датасета критичности вершин через прогоны симулятора."""

from typing import List, Optional, Tuple

import networkx as nx
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh
import torch
from torch_geometric.data import Data

from src.graph_loader import generate_barabasi_albert, graph_to_sparse_adj
from src.simulator import estimate_node_criticality


def compute_spectral_radius(adj: sp.csr_matrix) -> float:
    """Вычисляет наибольшее собственное значение матрицы смежности lambda_max(A).

    Использует итерационный метод Ланцоша (eigsh) без построения плотной матрицы.
    Для неориентированного графа A симметрична, поэтому все собственные значения
    вещественны, а по теореме Перрона–Фробениуса lambda_max > 0.
    """
    if adj.shape[0] <= 2:
        vals = np.linalg.eigvalsh(adj.toarray())
        return float(np.max(vals))
    vals = eigsh(adj.astype(np.float64), k=1, which="LA", return_eigenvectors=False)
    return float(vals[0])


def suggest_epidemic_beta(
    adj: sp.csr_matrix,
    gamma: float = 1.0,
    supercritical_factor: float = 2.5,
) -> float:
    """Подбирает вероятность заражения beta выше эпидемического порога.

    Эпидемический порог (mean-field приближение): beta_c = gamma / lambda_max(A).
    Значение beta = supercritical_factor * beta_c даёт выраженные каскады:
    они охватывают заметную долю сети (обычно 10–40%), но не тривиальные 100%.
    """
    lambda_max = compute_spectral_radius(adj)
    if lambda_max <= 0:
        return 0.1
    beta = supercritical_factor * (gamma / lambda_max)
    return float(np.clip(beta, 0.005, 0.95))


def extract_node_features(
    graph: nx.Graph,
    adj: sp.csr_matrix,
    normalize: bool = True,
) -> Tuple[np.ndarray, List[str]]:
    """Вычисляет матрицу структурных признаков вершин X формы (N, F).

    Все признаки вычисляются быстро на CPU (разреженные матричные операции
    или линейный обход O(|V| + |E|)) — без дорогих глобальных центральностей
    вроде Betweenness.

    Признаки (8 быстрых структурных и масштабно-инвариантных признаков):
        1. log_degree          — log(1 + d_i), масштаб локальной связности.
        2. bridge_potential    — log(1 + d_i) * (1 - C_i), потенциал вершины-моста.
        3. log_effective_size  — log(1 + E_i), эффективный размер Бёрта (число
                                 неизбыточных соседей: E_i = d_i - 2*t_i / d_i).
        4. local_hub_ratio     — log(1 + d_i) - mean_nbr_log_deg, инвариантный к
                                 общей плотности графа показатель локального хаба.
        5. mean_nbr_log_deg    — средняя log-степень соседей: (A @ log(1 + d)) / d.
        6. two_hop_log_deg     — log(1 + (A @ d)_i), суммарная связность 2-го порядка.
        7. clustering_coeff    — локальный коэффициент кластеризации через треугольники
                                 t_i = 0.5 * sum_j ((A^2) * A)_{ij} (для d_i < 2 берётся среднее).
        8. log_k_core          — log(1 + k-core(i)), глубина вершины в ядре сети.

    Returns:
        (X, feature_names), где X имеет форму (N, 8) и тип float32.
    """
    n = adj.shape[0]
    adj_f = adj.astype(np.float64)

    # 1. Степень вершины: d = A @ 1
    deg = np.asarray(adj_f.sum(axis=1)).ravel()
    safe_deg = np.where(deg > 0, deg, 1.0)
    log_deg = np.log1p(deg)

    # 5. Средняя log-степень соседей: (A @ log(1 + d)) / d
    nbr_log_deg_sum = np.asarray(adj_f @ log_deg).ravel()
    mean_nbr_log_deg = np.where(deg > 0, nbr_log_deg_sum / safe_deg, 0.0)

    # 4. Относительный локальный хаб (инвариантен к средней плотности сети)
    local_hub_ratio = log_deg - mean_nbr_log_deg

    # 6. Охват 2-го порядка: сумма степеней всех соседей (A @ d)_i = (A^2 @ 1)_i
    two_hop_sum = np.asarray(adj_f @ deg).ravel()
    two_hop_log_deg = np.log1p(two_hop_sum)

    # 7. Локальный коэффициент кластеризации через разреженное произведение:
    #    2 * t_i = sum_j ((A^2) \odot A)_{ij}.
    a2 = adj_f @ adj_f
    two_triangles = np.asarray(a2.multiply(adj_f).sum(axis=1)).ravel()
    denom = deg * (deg - 1.0)
    clustering = np.zeros_like(deg, dtype=np.float64)
    np.divide(two_triangles, denom, out=clustering, where=denom > 0)
    clustering = np.clip(clustering, 0.0, 1.0)

    # 3. Эффективный размер Бёрта (Burt's Effective Size): E_i = d_i - 2*t_i / d_i
    #    Внутри плотной клики E_i ~ 1..2; у моста между сообществами E_i ~ d_i!
    effective_size = np.where(deg > 0, deg - (two_triangles / safe_deg), 0.0)
    effective_size = np.maximum(effective_size, 0.0)
    log_effective_size = np.log1p(effective_size)

    # Для вершин степени < 2 треугольники не определены: заполняем средним C по графу,
    # чтобы после Z-score стандартизации листья не давали ложный выброс "моста".
    valid_c = denom > 0
    if np.any(valid_c) and np.any(~valid_c):
        clustering[~valid_c] = float(np.mean(clustering[valid_c]))

    # 2. Потенциал моста (structural hole): высокий только при большой степени и низкой кластеризации
    bridge_potential = log_deg * (1.0 - clustering)

    # 8. K-core (ядро графа) — вычисляется за O(|V| + |E|)
    core_dict = nx.core_number(graph)
    nodes_sorted = sorted(graph.nodes())
    k_core = np.array([core_dict[u] for u in nodes_sorted], dtype=np.float64)
    log_k_core = np.log1p(k_core)

    features = np.column_stack(
        [
            log_deg,
            bridge_potential,
            log_effective_size,
            local_hub_ratio,
            mean_nbr_log_deg,
            two_hop_log_deg,
            clustering,
            log_k_core,
        ]
    ).astype(np.float32)

    feature_names = [
        "log_degree",
        "bridge_potential",
        "log_effective_size",
        "local_hub_ratio",
        "mean_nbr_log_deg",
        "two_hop_log_deg",
        "clustering_coeff",
        "log_k_core",
    ]

    if normalize:
        # Z-score стандартизация + мягкое ограничение выбросов для стабильного zero-shot переноса
        mean = features.mean(axis=0, keepdims=True)
        std = features.std(axis=0, keepdims=True)
        features = (features - mean) / (std + 1e-6)
        features = np.clip(features, -4.0, 4.0)

    assert features.shape == (n, len(feature_names))
    return features, feature_names


def adj_to_edge_index(adj: sp.csr_matrix) -> torch.Tensor:
    """Преобразует разреженную матрицу смежности A в тензор edge_index формы (2, |E|) для PyG."""
    coo = adj.tocoo()
    edge_index = np.vstack((coo.row, coo.col)).astype(np.int64)
    return torch.from_numpy(edge_index)


def compute_blocking_target(
    graph: nx.Graph,
    cascade_criticality: np.ndarray,
    bridge_weight: float = 0.7,
    seed: int = 42,
) -> np.ndarray:
    """Вычисляет гибридный индекс критичности блокировки y_block in [0, 1].

    Комбинирует:
        - нормированную каскадную критичность c_v (насколько опасен узел как источник);
        - лог-нормированную центральность посредничества b_v (насколько узел является
          межкластерным мостом, перерезание которого останавливает каскад).

    На небольших обучающих графах (N <= 800) точный Betweenness считается быстро,
    что позволяет обучить GNN предсказывать межкластерные мосты за миллисекунды
    на огромных графах zero-shot!
    """
    n = graph.number_of_nodes()
    c_max = float(np.max(cascade_criticality))
    c_norm = cascade_criticality / (c_max + 1e-8)

    k = 300 if n > 1500 else None
    bc_dict = nx.betweenness_centrality(graph, k=k, normalized=True, seed=seed)
    nodes_sorted = sorted(graph.nodes())
    bc = np.array([bc_dict[u] for u in nodes_sorted], dtype=np.float64)

    # Логарифмическое сжатие степенного хвоста Betweenness
    bc_log = np.log1p(bc * float(n))
    bc_max = float(np.max(bc_log))
    bc_norm = bc_log / (bc_max + 1e-8)

    target = (1.0 - bridge_weight) * c_norm + bridge_weight * bc_norm
    return target.astype(np.float32)


def build_pyg_data(
    graph: nx.Graph,
    adj: sp.csr_matrix,
    beta: Optional[float] = None,
    gamma: float = 1.0,
    supercritical_factor: float = 2.5,
    num_trials: int = 50,
    batch_size: int = 256,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    seed: int = 42,
    compute_targets: bool = True,
    target_mode: str = "blocking",
    bridge_weight: float = 0.7,
) -> Data:
    """Собирает объект torch_geometric.data.Data для одного графа.

    Параметр `target_mode`:
        - "spreader": классическая критичность c_v = E[|Cascade(v)| / N].
        - "blocking": гибридный индекс блокировки (c_v + межкластерный Betweenness),
                      специально заточенный под задачу подавления каскадов.
    """
    lambda_max = compute_spectral_radius(adj)
    if beta is None:
        beta = suggest_epidemic_beta(
            adj, gamma=gamma, supercritical_factor=supercritical_factor
        )

    features, feature_names = extract_node_features(graph, adj, normalize=True)
    x = torch.from_numpy(features)
    edge_index = adj_to_edge_index(adj)

    n = adj.shape[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)

    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_mask = torch.zeros(n, dtype=torch.bool)
    val_mask = torch.zeros(n, dtype=torch.bool)
    test_mask = torch.zeros(n, dtype=torch.bool)

    train_mask[perm[:n_train]] = True
    val_mask[perm[n_train : n_train + n_val]] = True
    test_mask[perm[n_train + n_val :]] = True

    y = None
    y_cascade = None
    if compute_targets:
        criticality = estimate_node_criticality(
            adj=adj,
            beta=beta,
            gamma=gamma,
            num_trials=num_trials,
            batch_size=batch_size,
            seed=seed,
        )
        y_cascade = torch.from_numpy(criticality.astype(np.float32))
        if target_mode == "blocking":
            blocking_y = compute_blocking_target(
                graph=graph,
                cascade_criticality=criticality,
                bridge_weight=bridge_weight,
                seed=seed,
            )
            y = torch.from_numpy(blocking_y)
        elif target_mode == "spreader":
            y = y_cascade
        else:
            raise ValueError(f"Неизвестный target_mode: '{target_mode}'. Ожидается 'blocking' или 'spreader'.")

    data = Data(
        x=x,
        edge_index=edge_index,
        y=y,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
    )
    data.y_cascade = y_cascade
    data.target_mode = target_mode
    data.feature_names = feature_names
    data.beta = float(beta)
    data.gamma = float(gamma)
    data.lambda_max = float(lambda_max)
    return data


def _generate_multi_ego_graph(n_nodes: int, seed: int) -> nx.Graph:
    """Генерирует модульный граф из плотных сообществ с высокой кластеризацией и редкими мостами.

    Структурно имитирует реальные социальные сети (ego-круги + связующие узлы-мосты).
    """
    rng = np.random.default_rng(seed)
    num_comms = 6
    base = n_nodes // num_comms
    sizes = [base] * num_comms
    sizes[0] += n_nodes - sum(sizes)

    graphs = []
    offsets = []
    cur = 0
    for idx, sz in enumerate(sizes):
        m_local = int(rng.integers(4, 8))
        sub = nx.powerlaw_cluster_graph(n=sz, m=min(m_local, sz - 1), p=0.75, seed=seed + idx * 17)
        graphs.append(sub)
        offsets.append((cur, cur + sz))
        cur += sz

    g = nx.disjoint_union_all(graphs)

    # Сшиваем сообщества малым числом «узлов-мостов» (именно так устроены соцсети!)
    for i in range(num_comms):
        for j in range(i + 1, num_comms):
            if rng.random() < 0.65:
                s1, e1 = offsets[i]
                s2, e2 = offsets[j]
                n_bridges = int(rng.integers(2, 6))
                u_nodes = rng.integers(s1, e1, size=n_bridges)
                v_nodes = rng.integers(s2, e2, size=n_bridges)
                for u, v in zip(u_nodes, v_nodes):
                    g.add_edge(int(u), int(v))

    # Гарантируем связность
    comps = list(nx.connected_components(g))
    for k in range(len(comps) - 1):
        u = next(iter(comps[k]))
        v = next(iter(comps[k + 1]))
        g.add_edge(u, v)

    g.remove_edges_from(nx.selfloop_edges(g))
    return nx.convert_node_labels_to_integers(g, ordering="sorted")


def _generate_diverse_synthetic_graph(
    idx: int, n_nodes: int, m_edges: int, seed: int
) -> nx.Graph:
    """Генерирует разнообразные топологии для устойчивого индуктивного обучения GNN.

    Чередует три семейства сложных сетей:
        - Multi-Ego Modular: плотные сообщества (высокая кластеризация) + редкие мосты;
        - Holme–Kim (powerlaw_cluster): безмасштабный граф с треугольниками;
        - Stochastic Block Model (SBM): классическая модульная сеть.
    """
    kind = idx % 3
    if kind == 0:
        return _generate_multi_ego_graph(n_nodes=n_nodes, seed=seed)
    if kind == 1:
        return nx.powerlaw_cluster_graph(n=n_nodes, m=max(3, m_edges + 2), p=0.65, seed=seed)
    num_blocks = 6
    base = n_nodes // num_blocks
    sizes = [base] * num_blocks
    sizes[0] += n_nodes - sum(sizes)
    p_in = min(0.28, max(0.10, 14.0 / max(base, 1)))
    p_out = p_in * 0.025
    probs = np.full((num_blocks, num_blocks), p_out, dtype=np.float64)
    np.fill_diagonal(probs, p_in)
    g = nx.stochastic_block_model(sizes, probs.tolist(), seed=seed)
    g.remove_edges_from(nx.selfloop_edges(g))
    return nx.convert_node_labels_to_integers(g, ordering="sorted")


def build_inductive_dataset(
    num_train_graphs: int = 6,
    n_nodes: int = 600,
    m_edges: int = 3,
    beta: Optional[float] = None,
    gamma: float = 1.0,
    supercritical_factor: float = 2.5,
    num_trials: int = 40,
    seed: int = 42,
    target_mode: str = "blocking",
    bridge_weight: float = 0.7,
) -> Tuple[List[Data], Data]:
    """Создаёт индуктивный датасет: набор разнообразных обучающих графов и валидационный граф.

    Индуктивный режим позволяет обучить GNN на наборе синтетических графов разных
    топологий (сообщества с мостами + хабы + треугольники), а затем применять её zero-shot
    (без Монте-Карло и без расчёта Betweenness!) на совершенно новой реальной сети.
    """
    train_graphs: List[Data] = []
    for i in range(num_train_graphs):
        g = _generate_diverse_synthetic_graph(i, n_nodes=n_nodes, m_edges=m_edges, seed=seed + i)
        adj = graph_to_sparse_adj(g)
        data = build_pyg_data(
            graph=g,
            adj=adj,
            beta=beta,
            gamma=gamma,
            supercritical_factor=supercritical_factor,
            num_trials=num_trials,
            seed=seed + i * 100,
            compute_targets=True,
            target_mode=target_mode,
            bridge_weight=bridge_weight,
        )
        train_graphs.append(data)

    g_val = _generate_diverse_synthetic_graph(0, n_nodes=n_nodes, m_edges=m_edges, seed=seed + 999)
    adj_val = graph_to_sparse_adj(g_val)
    val_data = build_pyg_data(
        graph=g_val,
        adj=adj_val,
        beta=beta,
        gamma=gamma,
        supercritical_factor=supercritical_factor,
        num_trials=num_trials,
        seed=seed + 999,
        compute_targets=True,
        target_mode=target_mode,
        bridge_weight=bridge_weight,
    )
    return train_graphs, val_data
