"""Графовые нейронные сети (GCN / GAT) для предсказания критичности вершин."""

import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.sparse as sp
from scipy.stats import spearmanr
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, GCNConv, SAGEConv

from src.sampler import CSRNeighborSampler, SampledMiniBatch, edge_index_to_csr


class CriticalityGNN(nn.Module):
    """Графовая нейросеть для регрессии и ранжирования критичности вершин.

    Поддерживает три архитектуры message passing:
        - "gcn":  H^{(l+1)} = sigma(D^{-1/2} A_tilde D^{-1/2} H^{(l)} W^{(l)})
        - "gat":  H^{(l+1)} = sigma(alpha^{(l)} H^{(l)} W^{(l)}) с multi-head attention
        - "sage": h_i^{(l+1)} = sigma(W_self h_i + W_nbr * mean_{j in N_s(i)} h_j)
                  (GraphSAGE — строчно-стохастическая агрегация с нативной поддержкой
                   двудольного mini-batch сэмплирования окрестностей)

    Для защиты от over-smoothing (схлопывания представлений к главному
    собственному вектору оператора A_hat) используются skip-связи (residual)
    и LayerNorm на каждом слое.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 64,
        num_layers: int = 3,
        arch: Literal["gcn", "gat", "sage"] = "gat",
        heads: int = 4,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        if arch not in ("gcn", "gat", "sage"):
            raise ValueError(
                f"Неизвестная архитектура '{arch}'. Ожидается 'gcn', 'gat' или 'sage'."
            )
        if arch == "gat" and hidden_dim % heads != 0:
            raise ValueError(
                f"Для GAT hidden_dim ({hidden_dim}) должен делиться на heads ({heads})."
            )

        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.arch = arch
        self.heads = heads
        self.dropout = dropout

        self.input_proj = nn.Linear(in_channels, hidden_dim)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        for _ in range(num_layers):
            if arch == "gcn":
                conv = GCNConv(hidden_dim, hidden_dim)
            elif arch == "sage":
                conv = SAGEConv(hidden_dim, hidden_dim, aggr="mean")
            else:
                conv = GATConv(
                    in_channels=hidden_dim,
                    out_channels=hidden_dim // heads,
                    heads=heads,
                    concat=True,
                    dropout=dropout,
                )
            self.convs.append(conv)
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Full-batch прямой проход: (X, edge_index) -> вектор оценок формы (N,)."""
        h = self.input_proj(x)
        for conv, norm in zip(self.convs, self.norms):
            delta = conv(h, edge_index)
            delta = norm(delta)
            delta = F.gelu(delta)
            delta = F.dropout(delta, p=self.dropout, training=self.training)
            # Residual connection: (I + F_l)(h) — сохраняет локальную информацию вершины
            h = h + delta

        out = self.head(h).squeeze(-1)
        return out

    def forward_minibatch(
        self, x_sub: torch.Tensor, batch: SampledMiniBatch
    ) -> torch.Tensor:
        """Эффективный mini-batch прямой проход по Message Flow Graph (MFG).

        Для SAGE и GAT на каждом слое выполняется двудольное сужение (x_src, x_dst),
        так что последний слой вычисляет признаки только для |B_0| целевых вершин!
        Возвращает вектор оценок формы (batch.batch_size,).
        """
        if self.arch == "gcn" or len(batch.layer_adjs) != len(self.convs):
            out_all = self.forward(x_sub, batch.unified_edge_index)
            return out_all[: batch.batch_size]

        h = self.input_proj(x_sub)
        for conv, norm, (edge_index_l, dst_size) in zip(
            self.convs, self.norms, batch.layer_adjs
        ):
            h_dst = h[:dst_size]
            delta = conv((h, h_dst), edge_index_l)
            delta = norm(delta)
            delta = F.gelu(delta)
            delta = F.dropout(delta, p=self.dropout, training=self.training)
            h = h_dst + delta

        return self.head(h).squeeze(-1)


def pairwise_ranking_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_pairs: int = 2048,
    temperature: float = 10.0,
    min_target_diff: float = 1e-3,
    top_focus_ratio: float = 0.5,
    top_pool_frac: float = 0.15,
) -> torch.Tensor:
    """Top-weighted попарный логистический ranking loss для точного ранжирования вершин.

    Половина пар сэмплируется равномерно по всему графу (глобальный порядок / Spearman),
    а вторая половина (доля `top_focus_ratio`) обязательно включает хотя бы одну вершину
    из верхних `top_pool_frac` самых опасных узлов — это концентрирует градиенты
    на точности выбора топ-1%..5% вершин для бюджета блокировки.
    """
    n = preds.numel()
    if n < 2:
        return preds.new_tensor(0.0)

    device = preds.device
    n_top_pairs = int(num_pairs * top_focus_ratio)
    n_rand_pairs = num_pairs - n_top_pairs

    # 1. Равномерные случайные пары по всему графу
    idx_a_rand = torch.randint(0, n, (n_rand_pairs,), device=device)
    idx_b_rand = torch.randint(0, n, (n_rand_pairs,), device=device)

    # 2. Топ-ориентированные пары: одна вершина из пула самых критичных, вторая — случайная
    #    (и часть пар внутри самого топа, чтобы чётко разделять 1% vs 2% vs 5%)
    k_pool = max(2, int(round(n * top_pool_frac)))
    top_indices = torch.topk(targets, k=k_pool, largest=True).indices
    n_top_vs_all = n_top_pairs // 2
    n_top_vs_top = n_top_pairs - n_top_vs_all

    idx_a_top1 = top_indices[torch.randint(0, k_pool, (n_top_vs_all,), device=device)]
    idx_b_top1 = torch.randint(0, n, (n_top_vs_all,), device=device)

    idx_a_top2 = top_indices[torch.randint(0, k_pool, (n_top_vs_top,), device=device)]
    idx_b_top2 = top_indices[torch.randint(0, k_pool, (n_top_vs_top,), device=device)]

    idx_a = torch.cat([idx_a_rand, idx_a_top1, idx_a_top2])
    idx_b = torch.cat([idx_b_rand, idx_b_top1, idx_b_top2])

    y_diff = targets[idx_a] - targets[idx_b]
    valid = y_diff.abs() > min_target_diff
    if not torch.any(valid):
        return preds.new_tensor(0.0)

    sign = torch.sign(y_diff[valid])  # +1 если y_a > y_b, -1 если y_b > y_a
    pred_diff = (preds[idx_a[valid]] - preds[idx_b[valid]]) * sign
    return F.softplus(-temperature * pred_diff).mean()


def combined_criticality_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    rank_weight: float = 0.25,
    huber_beta: float = 0.05,
) -> torch.Tensor:
    """Комбинированная функция потерь: Huber (Smooth L1) + Pairwise Ranking Loss."""
    reg_loss = F.smooth_l1_loss(preds, targets, beta=huber_beta)
    if rank_weight <= 0.0:
        return reg_loss
    rank_loss = pairwise_ranking_loss(preds, targets)
    return reg_loss + rank_weight * rank_loss


def evaluate_predictions(
    preds: np.ndarray,
    targets: np.ndarray,
    top_k_frac: float = 0.05,
) -> Dict[str, float]:
    """Вычисляет метрики качества предсказания и ранжирования критичности."""
    preds = np.asarray(preds, dtype=np.float64).ravel()
    targets = np.asarray(targets, dtype=np.float64).ravel()

    rmse = float(np.sqrt(np.mean((preds - targets) ** 2)))
    mae = float(np.mean(np.abs(preds - targets)))

    if np.std(preds) < 1e-12 or np.std(targets) < 1e-12:
        spearman = 0.0
    else:
        stat = spearmanr(preds, targets).statistic
        spearman = 0.0 if np.isnan(stat) else float(stat)

    k = max(1, int(round(len(targets) * top_k_frac)))
    true_top = set(np.argsort(targets)[-k:].tolist())
    pred_top = set(np.argsort(preds)[-k:].tolist())
    top_k_recall = len(true_top & pred_top) / float(k)

    return {
        "rmse": rmse,
        "mae": mae,
        "spearman": spearman,
        "top_k_recall": top_k_recall,
    }


@dataclass
class TrainingHistory:
    """История метрик по эпохам обучения."""

    train_loss: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    val_rmse: List[float] = field(default_factory=list)
    val_spearman: List[float] = field(default_factory=list)
    val_top5_recall: List[float] = field(default_factory=list)
    best_epoch: int = 0
    best_val_spearman: float = -1.0


def train_gnn(
    model: CriticalityGNN,
    train_data: Union[Data, Sequence[Data]],
    val_data: Optional[Data] = None,
    epochs: int = 200,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    rank_weight: float = 0.25,
    patience: int = 35,
    seed: int = 42,
    device: str = "cpu",
    verbose: bool = True,
) -> TrainingHistory:
    """Обучает CriticalityGNN в трансдуктивном или индуктивном режиме.

    Режимы:
        - Трансдуктивный: передан один объект Data (val_data=None).
          Используются data.train_mask и data.val_mask.
        - Индуктивный: передан список/кортеж графов train_data и отдельный val_data.
          Обучение идёт на всех вершинах train_data, валидация — на всех вершинах val_data.

    После обучения в `model` автоматически загружаются лучшие веса по валидационной
    корреляции Спирмена.
    """
    torch.manual_seed(seed)
    dev = torch.device(device)
    model.to(dev)

    transductive = isinstance(train_data, Data) and val_data is None
    if transductive:
        single_data = train_data.to(dev)
        train_list = [single_data]
        eval_graph = single_data
    else:
        train_list = [g.to(dev) for g in (train_data if isinstance(train_data, Sequence) else [train_data])]
        eval_graph = val_data.to(dev) if val_data is not None else train_list[-1]

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=lr * 0.05
    )

    history = TrainingHistory()
    best_state = copy.deepcopy(model.state_dict())
    best_score = -float("inf")
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0

        for g in train_list:
            optimizer.zero_grad()
            preds = model(g.x, g.edge_index)
            if transductive:
                mask = g.train_mask
                loss = combined_criticality_loss(preds[mask], g.y[mask], rank_weight=rank_weight)
            else:
                loss = combined_criticality_loss(preds, g.y, rank_weight=rank_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            total_train_loss += float(loss.item())

        scheduler.step()
        avg_train_loss = total_train_loss / len(train_list)

        # Валидация
        model.eval()
        with torch.no_grad():
            val_preds_all = model(eval_graph.x, eval_graph.edge_index)
            if transductive:
                v_mask = eval_graph.val_mask
                val_preds = val_preds_all[v_mask]
                val_targets = eval_graph.y[v_mask]
            else:
                val_preds = val_preds_all
                val_targets = eval_graph.y

            val_loss = float(
                combined_criticality_loss(val_preds, val_targets, rank_weight=rank_weight).item()
            )
            metrics = evaluate_predictions(
                val_preds.cpu().numpy(),
                val_targets.cpu().numpy(),
                top_k_frac=0.05,
            )

        history.train_loss.append(avg_train_loss)
        history.val_loss.append(val_loss)
        history.val_rmse.append(metrics["rmse"])
        history.val_spearman.append(metrics["spearman"])
        history.val_top5_recall.append(metrics["top_k_recall"])

        # Критерий отбора лучшей модели: корреляция Спирмена (ранжирование)
        score = metrics["spearman"]
        if score > best_score + 1e-4:
            best_score = score
            history.best_epoch = epoch
            history.best_val_spearman = score
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if verbose and (epoch == 1 or epoch % 25 == 0 or epoch == epochs):
            print(
                f"[Epoch {epoch:03d}/{epochs}] "
                f"train_loss={avg_train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"RMSE={metrics['rmse']:.4f} | Spearman={metrics['spearman']:.4f} | "
                f"Top5%={metrics['top_k_recall']:.3f}"
            )

        if epochs_no_improve >= patience:
            if verbose:
                print(
                    f"Early stopping на эпохе {epoch} "
                    f"(лучшая эпоха {history.best_epoch}, Spearman={best_score:.4f})."
                )
            break

    model.load_state_dict(best_state)
    return history


@torch.no_grad()
def predict_criticality(
    model: CriticalityGNN,
    data: Data,
    device: str = "cpu",
) -> np.ndarray:
    """Возвращает предсказанные индексы критичности для всех вершин графа (full-batch)."""
    dev = torch.device(device)
    model.eval()
    model.to(dev)
    g = data.to(dev)
    preds = model(g.x, g.edge_index)
    return preds.cpu().numpy().astype(np.float32)


@torch.no_grad()
def predict_criticality_minibatch(
    model: CriticalityGNN,
    data: Data,
    adj: Optional[sp.csr_matrix] = None,
    fanouts: Sequence[int] = (15, 10, 5),
    batch_size: int = 256,
    seed: int = 42,
    device: str = "cpu",
) -> np.ndarray:
    """Mini-batch инференс с сэмплированием окрестностей (O(batch * prod(fanouts)) памяти).

    Позволяет запускать GNN на очень больших графах на обычном CPU без загрузки
    всех активаций графа в память одновременно.
    """
    dev = torch.device(device)
    model.eval()
    model.to(dev)

    n = data.x.shape[0]
    csr = adj if adj is not None else edge_index_to_csr(data.edge_index, n)
    sampler = CSRNeighborSampler(
        adj=csr,
        fanouts=fanouts,
        batch_size=batch_size,
        shuffle=False,
        seed=seed,
    )

    preds = np.empty(n, dtype=np.float32)
    x_cpu = data.x.cpu()

    for batch in sampler:
        x_sub = x_cpu[batch.node_ids].to(dev)
        if dev.type != "cpu":
            batch.layer_adjs = [(ei.to(dev), sz) for ei, sz in batch.layer_adjs]
            batch.unified_edge_index = batch.unified_edge_index.to(dev)

        out = model.forward_minibatch(x_sub, batch)
        target_ids = batch.node_ids[: batch.batch_size].numpy()
        preds[target_ids] = out.cpu().numpy()

    return preds


def train_gnn_minibatch(
    model: CriticalityGNN,
    train_data: Union[Data, Sequence[Data]],
    val_data: Optional[Data] = None,
    fanouts: Sequence[int] = (15, 10, 5),
    batch_size: int = 128,
    epochs: int = 120,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    rank_weight: float = 0.25,
    patience: int = 30,
    seed: int = 42,
    device: str = "cpu",
    verbose: bool = True,
) -> TrainingHistory:
    """Обучает CriticalityGNN в режиме mini-batch сэмплирования окрестностей (GraphSAGE).

    На каждой эпохе вершины разбиваются на мини-батчи размера `batch_size`, для каждого
    батча строится локальный k-hop подграф через `CSRNeighborSampler`, и выполняется
    шаг градиентного спуска AdamW — память ограничена O(batch_size * prod(fanouts)).
    """
    torch.manual_seed(seed)
    dev = torch.device(device)
    model.to(dev)

    transductive = isinstance(train_data, Data) and val_data is None
    if transductive:
        train_list = [train_data]
        eval_graph = train_data
    else:
        train_list = list(train_data) if isinstance(train_data, Sequence) else [train_data]
        eval_graph = val_data if val_data is not None else train_list[-1]

    # Предвычисляем CSR и сэмплеры ровно один раз на старте
    samplers: List[Tuple[Data, CSRNeighborSampler]] = []
    for idx, g in enumerate(train_list):
        n_g = g.x.shape[0]
        csr_g = edge_index_to_csr(g.edge_index, n_g)
        target_nodes = np.flatnonzero(g.train_mask.cpu().numpy()) if transductive else None
        samplers.append(
            (
                g,
                CSRNeighborSampler(
                    adj=csr_g,
                    node_indices=target_nodes,
                    fanouts=fanouts,
                    batch_size=batch_size,
                    shuffle=True,
                    seed=seed + idx * 31,
                ),
            )
        )

    eval_csr = edge_index_to_csr(eval_graph.edge_index, eval_graph.x.shape[0])

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs), eta_min=lr * 0.05
    )

    history = TrainingHistory()
    best_state = copy.deepcopy(model.state_dict())
    best_score = -float("inf")
    epochs_no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_batches = 0

        for g, sampler in samplers:
            x_cpu = g.x.cpu()
            y_cpu = g.y.cpu()
            for batch in sampler:
                optimizer.zero_grad()
                x_sub = x_cpu[batch.node_ids].to(dev)
                target_ids = batch.node_ids[: batch.batch_size]
                y_batch = y_cpu[target_ids].to(dev)

                if dev.type != "cpu":
                    batch.layer_adjs = [(ei.to(dev), sz) for ei, sz in batch.layer_adjs]
                    batch.unified_edge_index = batch.unified_edge_index.to(dev)

                preds = model.forward_minibatch(x_sub, batch)
                loss = combined_criticality_loss(preds, y_batch, rank_weight=rank_weight)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()

                total_loss += float(loss.item())
                total_batches += 1

        scheduler.step()
        avg_train_loss = total_loss / max(1, total_batches)

        # Валидация через mini-batch инференс
        val_preds_all = predict_criticality_minibatch(
            model=model,
            data=eval_graph,
            adj=eval_csr,
            fanouts=fanouts,
            batch_size=max(batch_size, 256),
            seed=seed,
            device=device,
        )
        if transductive:
            v_mask = eval_graph.val_mask.cpu().numpy()
            val_preds = val_preds_all[v_mask]
            val_targets = eval_graph.y.cpu().numpy()[v_mask]
        else:
            val_preds = val_preds_all
            val_targets = eval_graph.y.cpu().numpy()

        val_loss = float(
            combined_criticality_loss(
                torch.from_numpy(val_preds),
                torch.from_numpy(val_targets),
                rank_weight=rank_weight,
            ).item()
        )
        metrics = evaluate_predictions(val_preds, val_targets, top_k_frac=0.05)

        history.train_loss.append(avg_train_loss)
        history.val_loss.append(val_loss)
        history.val_rmse.append(metrics["rmse"])
        history.val_spearman.append(metrics["spearman"])
        history.val_top5_recall.append(metrics["top_k_recall"])

        score = metrics["spearman"]
        if score > best_score + 1e-4:
            best_score = score
            history.best_epoch = epoch
            history.best_val_spearman = score
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if verbose and (epoch == 1 or epoch % 20 == 0 or epoch == epochs):
            print(
                f"[MB Epoch {epoch:03d}/{epochs}] "
                f"train_loss={avg_train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"RMSE={metrics['rmse']:.4f} | Spearman={metrics['spearman']:.4f} | "
                f"Top5%={metrics['top_k_recall']:.3f}"
            )

        if epochs_no_improve >= patience:
            if verbose:
                print(
                    f"Early stopping (mini-batch) на эпохе {epoch} "
                    f"(лучшая эпоха {history.best_epoch}, Spearman={best_score:.4f})."
                )
            break

    model.load_state_dict(best_state)
    return history


def save_checkpoint(
    model: CriticalityGNN,
    path: str | Path,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Сохраняет веса модели и её архитектуру в компактный .pt чекпоинт (~70 КБ)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "state_dict": model.state_dict(),
        "config": {
            "in_channels": model.in_channels,
            "hidden_dim": model.hidden_dim,
            "num_layers": model.num_layers,
            "arch": model.arch,
            "heads": model.heads,
            "dropout": model.dropout,
        },
        "metadata": metadata or {},
    }
    torch.save(payload, out_path)
    return out_path


def load_checkpoint(
    path: str | Path,
    device: str = "cpu",
) -> Tuple[CriticalityGNN, Dict[str, Any]]:
    """Загружает обученную CriticalityGNN из .pt чекпоинта для мгновенного инференса."""
    payload = torch.load(Path(path), map_location=torch.device(device), weights_only=False)
    model = CriticalityGNN(**payload["config"])
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload.get("metadata", {})
    