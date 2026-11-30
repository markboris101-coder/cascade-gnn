"""Эксперименты по подавлению каскадов при ограниченном бюджете и визуализация."""

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import scipy.sparse as sp

from src.baselines import select_top_k_nodes
from src.model import TrainingHistory, evaluate_predictions
from src.simulator import evaluate_suppression


@dataclass
class SuppressionRecord:
    """Результат одного эксперимента по подавлению каскада."""

    method: str
    budget_frac: float
    num_blocked: int
    mean_cascade: float
    std_cascade: float
    reduction_pct: float
    runtime_ms: float


def run_suppression_benchmark(
    adj: sp.csr_matrix,
    method_scores: Dict[str, np.ndarray],
    method_runtimes_ms: Dict[str, float],
    budgets: Sequence[float] = (0.01, 0.02, 0.05),
    beta: float = 0.15,
    gamma: float = 1.0,
    num_runs: int = 500,
    num_seeds: int = 1,
    random_repeats: int = 5,
    seed: int = 42,
) -> Tuple[float, float, List[SuppressionRecord]]:
    """Сравнивает эффективность подавления каскадов всеми методами при заданных бюджетах.

    Для метода 'Random' усредняет результат по `random_repeats` независимым случайным
    наборам заблокированных вершин, чтобы снизить дисперсию бейзлайна.

    Returns:
        (unblocked_mean, unblocked_std, records)
    """
    n = adj.shape[0]
    unblocked_mean, unblocked_std = evaluate_suppression(
        adj=adj,
        blocked_nodes=[],
        beta=beta,
        gamma=gamma,
        num_runs=num_runs,
        num_seeds=num_seeds,
        seed=seed,
    )

    records: List[SuppressionRecord] = []
    rng = np.random.default_rng(seed + 1000)

    for budget in budgets:
        k = max(1, min(n, int(round(n * budget))))
        for method_name, scores in method_scores.items():
            if method_name == "Random":
                means = []
                stds = []
                for r in range(random_repeats):
                    blocked = rng.choice(n, size=k, replace=False)
                    m_val, s_val = evaluate_suppression(
                        adj=adj,
                        blocked_nodes=blocked,
                        beta=beta,
                        gamma=gamma,
                        num_runs=num_runs,
                        num_seeds=num_seeds,
                        seed=seed + r,
                    )
                    means.append(m_val)
                    stds.append(s_val)
                mean_c = float(np.mean(means))
                std_c = float(np.mean(stds))
            else:
                blocked = select_top_k_nodes(scores, budget)
                mean_c, std_c = evaluate_suppression(
                    adj=adj,
                    blocked_nodes=blocked,
                    beta=beta,
                    gamma=gamma,
                    num_runs=num_runs,
                    num_seeds=num_seeds,
                    seed=seed,
                )

            reduction = (
                (unblocked_mean - mean_c) / unblocked_mean * 100.0
                if unblocked_mean > 1e-12
                else 0.0
            )
            records.append(
                SuppressionRecord(
                    method=method_name,
                    budget_frac=float(budget),
                    num_blocked=k,
                    mean_cascade=mean_c,
                    std_cascade=std_c,
                    reduction_pct=reduction,
                    runtime_ms=method_runtimes_ms.get(method_name, 0.0),
                )
            )

    return unblocked_mean, unblocked_std, records


def print_and_save_results(
    unblocked_mean: float,
    unblocked_std: float,
    records: List[SuppressionRecord],
    output_dir: str | Path,
) -> Path:
    """Печатает сводную таблицу в консоль и сохраняет её в CSV."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "suppression_results.csv"

    print("\n" + "=" * 86)
    print(
        f"ИСХОДНЫЙ КАСКАД (без блокировки, 0%): "
        f"{unblocked_mean * 100:.2f}% ± {unblocked_std * 100:.2f}% сети"
    )
    print("=" * 86)
    header = (
        f"{'Метод':<15} | {'Бюджет':>7} | {'Узлов':>6} | "
        f"{'Каскад (%)':>11} | {'Подавление':>11} | {'Время (мс)':>10}"
    )
    print(header)
    print("-" * 86)

    for rec in records:
        print(
            f"{rec.method:<15} | {rec.budget_frac * 100:>6.1f}% | {rec.num_blocked:>6d} | "
            f"{rec.mean_cascade * 100:>10.2f}% | {rec.reduction_pct:>10.1f}% | "
            f"{rec.runtime_ms:>10.2f}"
        )
    print("=" * 86 + "\n")

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "method",
                "budget_frac",
                "num_blocked",
                "mean_cascade_frac",
                "std_cascade_frac",
                "reduction_pct",
                "runtime_ms",
            ]
        )
        writer.writerow(["No Blocking", 0.0, 0, unblocked_mean, unblocked_std, 0.0, 0.0])
        for rec in records:
            writer.writerow(
                [
                    rec.method,
                    rec.budget_frac,
                    rec.num_blocked,
                    rec.mean_cascade,
                    rec.std_cascade,
                    rec.reduction_pct,
                    rec.runtime_ms,
                ]
            )

    return csv_path


def plot_suppression_comparison(
    unblocked_mean: float,
    records: List[SuppressionRecord],
    budgets: Sequence[float],
    save_path: str | Path,
) -> None:
    """Строит сравнительный график подавления каскадов (размер каскада и % подавления)."""
    methods = list(dict.fromkeys(r.method for r in records))
    lookup = {(r.method, r.budget_frac): r for r in records}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=140)

    # Левый график: кривая среднего размера каскада от бюджета (0%..max)
    x_vals = [0.0] + [b * 100.0 for b in budgets]
    ax = axes[0]
    for method in methods:
        y_vals = [unblocked_mean * 100.0] + [
            lookup[(method, b)].mean_cascade * 100.0 for b in budgets
        ]
        lw = 2.8 if method.startswith("GNN") else 1.8
        marker = "s" if method.startswith("GNN") else "o"
        ax.plot(x_vals, y_vals, marker=marker, linewidth=lw, label=method)

    ax.set_title("Средний размер каскада при блокировке вершин")
    ax.set_xlabel("Бюджет блокировки (% вершин)")
    ax.set_ylabel("Доля заражённой сети (%)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=True)

    # Правый график: столбчатая диаграмма % подавления по бюджетам
    ax2 = axes[1]
    n_methods = len(methods)
    x_idx = np.arange(len(budgets))
    bar_width = 0.8 / max(1, n_methods)

    for i, method in enumerate(methods):
        offsets = x_idx + (i - (n_methods - 1) / 2.0) * bar_width
        vals = [lookup[(method, b)].reduction_pct for b in budgets]
        hatch = "//" if method.startswith("GNN") else None
        ax2.bar(offsets, vals, width=bar_width, label=method, hatch=hatch, edgecolor="black", linewidth=0.5)

    ax2.set_title("Относительное подавление каскада (выше = лучше)")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([f"{b * 100:.0f}%" for b in budgets])
    ax2.set_xlabel("Бюджет блокировки")
    ax2.set_ylabel("Снижение размера каскада (%)")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax2.legend(frameon=True, fontsize=8.5)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(
    histories: Dict[str, TrainingHistory],
    save_path: str | Path,
) -> None:
    """Строит графики обучения GNN: Loss, корреляция Спирмена и Top-5% Recall."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=140)

    for name, hist in histories.items():
        epochs = np.arange(1, len(hist.train_loss) + 1)
        axes[0].plot(epochs, hist.train_loss, linestyle="--", alpha=0.7, label=f"{name} train")
        axes[0].plot(epochs, hist.val_loss, linewidth=2.0, label=f"{name} val")
        axes[1].plot(epochs, hist.val_spearman, linewidth=2.0, label=name)
        axes[2].plot(epochs, hist.val_top5_recall, linewidth=2.0, label=name)

    axes[0].set_title("Функция потерь (Huber + Ranking)")
    axes[0].set_xlabel("Эпоха")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    axes[1].set_title("Валидационная корреляция Спирмена")
    axes[1].set_xlabel("Эпоха")
    axes[1].set_ylabel("Spearman rho")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    axes[2].set_title("Точность попадания в Top-5% опасных узлов")
    axes[2].set_xlabel("Эпоха")
    axes[2].set_ylabel("Top-5% Recall")
    axes[2].grid(True, linestyle="--", alpha=0.4)
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def plot_criticality_scatter(
    true_y: np.ndarray,
    pred_dict: Dict[str, np.ndarray],
    save_path: str | Path,
) -> None:
    """Строит диаграмму рассеяния: истинная критичность (Монте-Карло) vs предсказание GNN."""
    n_models = len(pred_dict)
    fig, axes = plt.subplots(1, n_models, figsize=(6.2 * n_models, 5.2), dpi=140)
    if n_models == 1:
        axes = [axes]

    y_min = float(np.min(true_y))
    y_max = float(np.max(true_y))

    for ax, (name, preds) in zip(axes, pred_dict.items()):
        metrics = evaluate_predictions(preds, true_y, top_k_frac=0.05)
        ax.scatter(true_y, preds, s=16, alpha=0.6, edgecolors="none")
        ax.plot([y_min, y_max], [y_min, y_max], "r--", linewidth=1.5, label="Идеал (y = x)")
        ax.set_title(
            f"{name}\nSpearman={metrics['spearman']:.3f}, "
            f"RMSE={metrics['rmse']:.4f}, Top-5%={metrics['top_k_recall']:.2f}"
        )
        ax.set_xlabel("Истинная критичность c_v (Монте-Карло)")
        ax.set_ylabel("Предсказанная критичность (GNN)")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def export_pyvis_network(
    graph: nx.Graph,
    criticality_scores: np.ndarray,
    blocked_nodes: Sequence[int],
    save_path: str | Path,
    max_nodes: int = 300,
) -> Optional[Path]:
    """Экспортирует интерактивную HTML-визуализацию графа через PyVis.

    Если вершин больше `max_nodes`, отображается индуцированный подграф из самых
    критичных вершин (плюс все заблокированные), чтобы визуализация не тормозила.
    """
    try:
        from pyvis.network import Network
    except ImportError:
        print("PyVis не установлен — интерактивная HTML-визуализация пропущена.")
        return None

    blocked_set = set(int(u) for u in blocked_nodes)
    n = graph.number_of_nodes()
    nodes_sorted = sorted(graph.nodes())

    if n > max_nodes:
        top_idx = set(np.argsort(criticality_scores)[-max_nodes:].tolist())
        selected = sorted(top_idx | blocked_set)
        sub_g = graph.subgraph([nodes_sorted[i] for i in selected]).copy()
    else:
        sub_g = graph

    c_min = float(np.min(criticality_scores))
    c_max = float(np.max(criticality_scores))
    span = max(c_max - c_min, 1e-8)

    net = Network(height="750px", width="100%", bgcolor="#111827", font_color="#f9fafb")
    net.barnes_hut(gravity=-4000, central_gravity=0.3, spring_length=95)

    for u in sub_g.nodes():
        score = float(criticality_scores[u])
        norm_s = (score - c_min) / span
        is_blocked = u in blocked_set
        if is_blocked:
            color = "#ef4444"
            size = 24
            shape = "diamond"
            label_tag = "[BLOCKED]"
        else:
            # Градиент от синего к жёлто-оранжевому по предсказанной критичности
            r_col = int(59 + 190 * norm_s)
            g_col = int(130 + 60 * (1.0 - abs(norm_s - 0.5) * 2.0))
            b_col = int(246 * (1.0 - norm_s))
            color = f"rgb({r_col},{g_col},{b_col})"
            size = 8 + 14 * norm_s
            shape = "dot"
            label_tag = ""

        net.add_node(
            int(u),
            label=f"{u} {label_tag}".strip(),
            title=f"Node {u} | Pred criticality: {score:.4f} | Deg: {graph.degree(u)}",
            color=color,
            size=size,
            shape=shape,
        )

    for u, v in sub_g.edges():
        net.add_edge(int(u), int(v), color="rgba(148, 163, 184, 0.35)")

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    net.save_graph(str(out_path))
    return out_path
