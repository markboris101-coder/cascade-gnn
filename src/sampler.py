"""Высокопроизводительный векторизованный mini-batch сэмплер окрестностей (GraphSAGE).

Работает напрямую поверх CSR-представления матрицы смежности (indptr, indices)
без циклов по вершинам и без сторонних C++-зависимостей (pyg-lib / torch-sparse).
"""

from dataclasses import dataclass
from typing import Iterator, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import torch


@dataclass
class SampledMiniBatch:
    """Локальный Message Flow Graph (MFG) для одного мини-батча вершин.

    Атрибуты:
        node_ids: глобальные индексы всех вовлечённых вершин формы (n_total,).
            Первые `batch_size` вершин — целевые узлы батча (B_0).
        batch_size: число целевых вершин |B_0|.
        layer_adjs: список из K пар (edge_index_l, dst_size_l) в порядке
            от ВНЕШНЕГО слоя к ВНУТРЕННЕМУ (для послойного сужения в SAGE / GAT).
        unified_edge_index: объединённый edge_index формы (2, |E_sub|) для
            архитектур без двудольного сужения (например, GCNConv).
    """

    node_ids: torch.Tensor
    batch_size: int
    layer_adjs: List[Tuple[torch.Tensor, int]]
    unified_edge_index: torch.Tensor


class CSRNeighborSampler:
    """Векторизованный k-hop сэмплер окрестностей на базе scipy.sparse.csr_matrix.

    Ключевые оптимизации под CPU:
        1. O(1) переиндексация global -> local через переиспользуемый плоский массив
           `_map` (очищаются только посещённые узлы: O(n_sub), а не O(N)!).
        2. Раздельная векторизованная выборка:
           - вершины со степенью <= fanout берут всех соседей без генерации случайных чисел;
           - вершины со степенью > fanout сэмплируют ровно `fanout` соседей за один
             C-уровневый вызов NumPy без Python-циклов.
        3. Послойное двудольное сужение (Message Flow Graph): на каждом слое GNN
           вычисляет активации только для нужных целевых узлов следующего слоя.
    """

    def __init__(
        self,
        adj: sp.csr_matrix,
        node_indices: Optional[np.ndarray] = None,
        fanouts: Sequence[int] = (15, 10, 5),
        batch_size: int = 128,
        shuffle: bool = True,
        seed: int = 42,
    ) -> None:
        if not sp.isspmatrix_csr(adj):
            adj = adj.tocsr()
        self.num_nodes = adj.shape[0]
        self.indptr = np.ascontiguousarray(adj.indptr, dtype=np.int64)
        self.indices = np.ascontiguousarray(adj.indices, dtype=np.int64)

        if node_indices is None:
            self.node_indices = np.arange(self.num_nodes, dtype=np.int64)
        else:
            self.node_indices = np.asarray(node_indices, dtype=np.int64)

        self.fanouts = tuple(int(f) for f in fanouts)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.rng = np.random.default_rng(seed)

        # Переиспользуемая таблица global_id -> local_id (-1 означает "не посещён").
        # Размер O(N) выделяется ровно ОДИН раз; на каждом батче очищается только O(n_sub).
        self._map = np.full(self.num_nodes, -1, dtype=np.int64)

    def __len__(self) -> int:
        n = len(self.node_indices)
        return (n + self.batch_size - 1) // self.batch_size

    def _sample_one_hop(
        self, frontier: np.ndarray, fanout: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Векторизованно сэмплирует до `fanout` соседей для каждой вершины из `frontier`.

        Возвращает пары (src_global, dst_global), где сигнал течёт src -> dst.
        """
        starts = self.indptr[frontier]
        ends = self.indptr[frontier + 1]
        degs = ends - starts

        has_nbrs = degs > 0
        if not np.any(has_nbrs):
            empty = np.empty(0, dtype=np.int64)
            return empty, empty

        f_active = frontier[has_nbrs]
        s_active = starts[has_nbrs]
        d_active = degs[has_nbrs]

        # Ветка 1: степень <= fanout — берём всех соседей без случайного сэмплирования
        small_mask = d_active <= fanout
        src_parts: List[np.ndarray] = []
        dst_parts: List[np.ndarray] = []

        if np.any(small_mask):
            f_sm = f_active[small_mask]
            s_sm = s_active[small_mask]
            d_sm = d_active[small_mask]

            total_sm = int(d_sm.sum())
            # Векторизованное разворачивание срезов CSR: [s_i, s_i+1, ..., s_i+d_i-1]
            cum = np.cumsum(d_sm)
            group_starts = cum - d_sm
            offsets = np.arange(total_sm, dtype=np.int64) - np.repeat(group_starts, d_sm)
            idx_sm = np.repeat(s_sm, d_sm) + offsets

            src_parts.append(self.indices[idx_sm])
            dst_parts.append(np.repeat(f_sm, d_sm))

        # Ветка 2: степень > fanout — векторизованная выборка ровно `fanout` соседей
        large_mask = ~small_mask
        if np.any(large_mask):
            f_lg = f_active[large_mask]
            s_lg = s_active[large_mask]
            d_lg = d_active[large_mask]

            m_lg = len(f_lg)
            rand_offsets = (
                self.rng.random((m_lg, fanout), dtype=np.float64) * d_lg[:, None]
            ).astype(np.int64)
            # Защита от редкого округления до d_lg
            np.minimum(rand_offsets, d_lg[:, None] - 1, out=rand_offsets)
            idx_lg = (s_lg[:, None] + rand_offsets).ravel()

            src_parts.append(self.indices[idx_lg])
            dst_parts.append(np.repeat(f_lg, fanout))

        src_all = src_parts[0] if len(src_parts) == 1 else np.concatenate(src_parts)
        dst_all = dst_parts[0] if len(dst_parts) == 1 else np.concatenate(dst_parts)
        return src_all, dst_all

    def sample_batch(self, seed_nodes: np.ndarray) -> SampledMiniBatch:
        """Строит Message Flow Graph (MFG) для заданного батча целевых вершин."""
        seed_nodes = np.asarray(seed_nodes, dtype=np.int64)
        batch_size = len(seed_nodes)

        # Регистрируем целевые вершины B_0 под локальными индексами 0..batch_size-1
        all_visited = seed_nodes.copy()
        self._map[seed_nodes] = np.arange(batch_size, dtype=np.int64)
        cur_count = batch_size

        # Сохраняем слои от внутреннего (B_0) к внешнему (B_K), затем развернём
        raw_layers: List[Tuple[np.ndarray, np.ndarray, int]] = []

        for fanout in self.fanouts:
            dst_size = cur_count
            # В настоящем Message Flow Graph сэмплируем соседей для ВСЕХ текущих узлов
            # слоя (0..dst_size-1), чтобы каждый узел получал сообщения на каждом слое GNN!
            src_g, dst_g = self._sample_one_hop(all_visited, fanout)

            if len(src_g) > 0:
                is_new = self._map[src_g] == -1
                if np.any(is_new):
                    new_nodes = np.unique(src_g[is_new])
                    new_local = np.arange(cur_count, cur_count + len(new_nodes), dtype=np.int64)
                    self._map[new_nodes] = new_local
                    all_visited = np.concatenate((all_visited, new_nodes))
                    cur_count += len(new_nodes)

                local_src = self._map[src_g]
                local_dst = self._map[dst_g]
            else:
                local_src = np.empty(0, dtype=np.int64)
                local_dst = np.empty(0, dtype=np.int64)

            raw_layers.append((local_src, local_dst, dst_size))

        # Очищаем _map за O(n_sub), не трогая весь граф
        self._map[all_visited] = -1

        # Разворачиваем порядок слоёв: слой 0 нейросети принимает самый внешний хоп
        layer_adjs: List[Tuple[torch.Tensor, int]] = []
        all_src_list: List[np.ndarray] = []
        all_dst_list: List[np.ndarray] = []

        for local_src, local_dst, dst_size in reversed(raw_layers):
            if len(local_src) > 0:
                edge_index = torch.from_numpy(np.vstack((local_src, local_dst)))
                all_src_list.append(local_src)
                all_dst_list.append(local_dst)
            else:
                edge_index = torch.empty((2, 0), dtype=torch.long)
            layer_adjs.append((edge_index, dst_size))

        if all_src_list:
            u_src = np.concatenate(all_src_list)
            u_dst = np.concatenate(all_dst_list)
            unified_edge_index = torch.from_numpy(np.vstack((u_src, u_dst)))
        else:
            unified_edge_index = torch.empty((2, 0), dtype=torch.long)

        return SampledMiniBatch(
            node_ids=torch.from_numpy(all_visited),
            batch_size=batch_size,
            layer_adjs=layer_adjs,
            unified_edge_index=unified_edge_index,
        )

    def __iter__(self) -> Iterator[SampledMiniBatch]:
        order = self.node_indices.copy()
        if self.shuffle:
            self.rng.shuffle(order)

        for start in range(0, len(order), self.batch_size):
            batch_seeds = order[start : start + self.batch_size]
            yield self.sample_batch(batch_seeds)


def edge_index_to_csr(edge_index: torch.Tensor, num_nodes: int) -> sp.csr_matrix:
    """Быстро преобразует PyG edge_index (2, |E|) обратно в CSR-матрицу для сэмплера."""
    ei = edge_index.detach().cpu().numpy()
    data = np.ones(ei.shape[1], dtype=np.float32)
    # В PyG ребро (src -> dst): для выборки входящих соседей вершины dst индексируем строки по dst!
    return sp.csr_matrix((data, (ei[1], ei[0])), shape=(num_nodes, num_nodes))
