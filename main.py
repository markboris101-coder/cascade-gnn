"""Точка входа для полного пайплайна: граф -> симулятор -> GNN -> сравнение и графики."""

import argparse
import os
from pathlib import Path
import tempfile
import time
from typing import Dict

# Настраиваем кэш Matplotlib в гарантированно доступную папку, чтобы не было предупреждений на Windows
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl_cascade_gnn"))

import numpy as np

from src.baselines import compute_all_baselines, select_top_k_nodes
from src.dataset import (
    build_inductive_dataset,
    build_pyg_data,
    compute_spectral_radius,
    suggest_epidemic_beta,
)
from src.experiment import (
    export_pyvis_network,
    plot_criticality_scatter,
    plot_suppression_comparison,
    plot_training_curves,
    print_and_save_results,
    run_suppression_benchmark,
)
from src.graph_loader import load_graph_matrices
from src.model import (
    CriticalityGNN,
    TrainingHistory,
    evaluate_predictions,
    load_checkpoint,
    predict_criticality,
    predict_criticality_minibatch,
    save_checkpoint,
    train_gnn,
    train_gnn_minibatch,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Моделирование и подавление информационных каскадов с помощью GNN"
    )
    parser.add_argument(
        "--mode",
        choices=["inductive", "transductive"],
        default="inductive",
        help="inductive: zero-shot на новом графе; transductive: обучение и тест на одном графе",
    )
    parser.add_argument(
        "--source",
        choices=["ba", "snap", "karate"],
        default="ba",
        help="Источник тестового графа: ba (Барабаши–Альберт), snap (файл), karate",
    )
    parser.add_argument("--snap-path", type=str, default=None, help="Путь к SNAP edge list файлу")
    parser.add_argument("--n-nodes", type=int, default=800, help="Число вершин для BA-графа")
    parser.add_argument("--m-edges", type=int, default=3, help="Параметр m для BA-графа")
    parser.add_argument(
        "--num-train-graphs",
        type=int,
        default=6,
        help="Число обучающих графов в индуктивном режиме (микс Holme–Kim, SBM и BA)",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=None,
        help="Вероятность заражения по ребру (по умолчанию подбирается по supercritical_factor * gamma / lambda_max)",
    )
    parser.add_argument(
        "--supercritical-factor",
        type=float,
        default=2.5,
        help="Множитель над эпидемическим порогом beta_c = gamma / lambda_max",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=1.0,
        help="Вероятность выхода I -> R (1.0 = Independent Cascade, <1.0 = SIR)",
    )
    parser.add_argument(
        "--trials",
        type=int,
        default=40,
        help="Число прогонов Монте-Карло на вершину для генерации разметки",
    )
    parser.add_argument(
        "--eval-runs",
        type=int,
        default=500,
        help="Число прогонов Монте-Карло при оценке подавления каскадов",
    )
    parser.add_argument("--epochs", type=int, default=150, help="Максимум эпох обучения GNN")
    parser.add_argument(
        "--budgets",
        type=float,
        nargs="+",
        default=[0.01, 0.02, 0.05],
        help="Доли заблокированных вершин (например: 0.01 0.02 0.05)",
    )
    parser.add_argument(
        "--target-mode",
        choices=["blocking", "spreader"],
        default="blocking",
        help="blocking: гибридный таргет (каскад + межкластерные мосты); spreader: только c_v",
    )
    parser.add_argument(
        "--bridge-weight",
        type=float,
        default=0.7,
        help="Вес межкластерного Betweenness в таргете blocking (0..1)",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="checkpoints",
        help="Папка для сохранения обученных весов (.pt)",
    )
    parser.add_argument(
        "--load-checkpoint",
        type=str,
        nargs="+",
        default=None,
        help="Один или несколько путей к .pt чекпоинтам (пропускает обучение и запускает zero-shot инференс)",
    )
    parser.add_argument(
        "--archs",
        choices=["gcn", "gat", "sage"],
        nargs="+",
        default=["gcn", "gat", "sage"],
        help="Какие архитектуры GNN обучать (gcn, gat, sage)",
    )
    parser.add_argument(
        "--minibatch",
        action="store_true",
        help="Использовать mini-batch сэмплирование окрестностей (GraphSAGE / CSRNeighborSampler)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Размер мини-батча вершин в режиме --minibatch",
    )
    parser.add_argument(
        "--fanouts",
        type=int,
        nargs="+",
        default=[15, 10, 5],
        help="Число сэмплируемых соседей по слоям (fanouts) в режиме --minibatch",
    )
    parser.add_argument("--output-dir", type=str, default="results", help="Папка для графиков и CSV")
    parser.add_argument("--seed", type=int, default=42, help="Seed для воспроизводимости")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Загрузка целевого графа и спектральный анализ
    print("=== 1. Загрузка целевого графа ===")
    graph, adj, _ = load_graph_matrices(
        source=args.source,
        path=args.snap_path,
        n=args.n_nodes,
        m=args.m_edges,
        seed=args.seed + 777,
    )
    n_nodes = graph.number_of_nodes()
    n_edges = graph.number_of_edges()
    lambda_max = compute_spectral_radius(adj)
    beta_c = args.gamma / lambda_max if lambda_max > 0 else 0.1
    beta = (
        args.beta
        if args.beta is not None
        else suggest_epidemic_beta(
            adj, gamma=args.gamma, supercritical_factor=args.supercritical_factor
        )
    )

    print(f"Граф ({args.source}): N={n_nodes}, |E|={n_edges}")
    print(
        f"Спектральный радиус lambda_max(A) = {lambda_max:.3f} | "
        f"Эпидемический порог beta_c = {beta_c:.4f} | Выбрано beta = {beta:.4f}, gamma = {args.gamma:.2f}"
    )

    # 2. Подготовка данных для обучения / инференса GNN
    print(f"\n=== 2. Генерация датасета ({args.mode} режим, target={args.target_mode}) ===")
    t0 = time.perf_counter()
    if args.load_checkpoint is not None:
        # Чистый zero-shot инференс из готового чекпоинта без повторного обучения!
        test_data = build_pyg_data(
            graph=graph,
            adj=adj,
            beta=beta,
            gamma=args.gamma,
            supercritical_factor=args.supercritical_factor,
            num_trials=args.trials,
            seed=args.seed + 777,
            compute_targets=False,
            target_mode=args.target_mode,
        )
        train_graphs = None
        val_data = None
    elif args.mode == "inductive":
        train_graphs, val_data = build_inductive_dataset(
            num_train_graphs=args.num_train_graphs,
            n_nodes=min(args.n_nodes, 600),
            m_edges=args.m_edges,
            beta=None,  # Каждый обучающий граф масштабируется по своему lambda_max
            gamma=args.gamma,
            supercritical_factor=args.supercritical_factor,
            num_trials=args.trials,
            seed=args.seed,
            target_mode=args.target_mode,
            bridge_weight=args.bridge_weight,
        )
        # На целевом графе считаем таргет ТОЛЬКО для честной оценки качества предсказаний и Oracle
        test_data = build_pyg_data(
            graph=graph,
            adj=adj,
            beta=beta,
            gamma=args.gamma,
            supercritical_factor=args.supercritical_factor,
            num_trials=args.trials,
            seed=args.seed + 777,
            compute_targets=True,
            target_mode=args.target_mode,
            bridge_weight=args.bridge_weight,
        )
    else:
        test_data = build_pyg_data(
            graph=graph,
            adj=adj,
            beta=beta,
            gamma=args.gamma,
            supercritical_factor=args.supercritical_factor,
            num_trials=args.trials,
            seed=args.seed,
            compute_targets=True,
            target_mode=args.target_mode,
            bridge_weight=args.bridge_weight,
        )
        train_graphs = test_data
        val_data = None

    print(f"Датасет готов за {time.perf_counter() - t0:.2f} с. Признаков на вершину: {test_data.x.shape[1]}")

    # 3. Обучение (или загрузка из чекпоинта) GNN
    in_channels = test_data.x.shape[1]
    gnn_scores: Dict[str, np.ndarray] = {}
    gnn_runtimes_ms: Dict[str, float] = {}
    histories: Dict[str, TrainingHistory] = {}

    if args.load_checkpoint is not None:
        mode_tag = f"mini-batch fanouts={args.fanouts}" if args.minibatch else "full-batch"
        print(f"\n=== 3. Загрузка обученных GNN из чекпоинтов ({len(args.load_checkpoint)} шт., {mode_tag}) ===")
        for ckpt_str in args.load_checkpoint:
            model, meta = load_checkpoint(ckpt_str)
            label = f"GNN-{model.arch.upper()}"
            if label in gnn_scores:
                label = f"{label}-{Path(ckpt_str).stem}"
            t_inf = time.perf_counter()
            if args.minibatch:
                preds = predict_criticality_minibatch(
                    model,
                    test_data,
                    adj=adj,
                    fanouts=args.fanouts,
                    batch_size=max(args.batch_size, 256),
                    seed=args.seed,
                )
            else:
                preds = predict_criticality(model, test_data)
            gnn_runtimes_ms[label] = (time.perf_counter() - t_inf) * 1000.0
            gnn_scores[label] = preds
            print(
                f"  {label} загружена из {Path(ckpt_str).name} "
                f"(target={meta.get('target_mode', '?')}) | "
                f"Инференс ({mode_tag}) на N={n_nodes}: {gnn_runtimes_ms[label]:.2f} мс"
            )
    else:
        mode_tag = f"mini-batch (bs={args.batch_size}, fanouts={args.fanouts})" if args.minibatch else "full-batch"
        print(f"\n=== 3. Обучение GNN ({', '.join(a.upper() for a in args.archs)} | {mode_tag}) ===")
        ckpt_dir = Path(args.checkpoint_dir)
        for arch in args.archs:
            label = f"GNN-{arch.upper()}"
            print(f"\n--- Обучение {label} ({mode_tag}) ---")
            model = CriticalityGNN(
                in_channels=in_channels,
                hidden_dim=64,
                num_layers=len(args.fanouts) if args.minibatch else 3,
                arch=arch,
                heads=4,
                dropout=0.15,
            )
            if args.minibatch:
                hist = train_gnn_minibatch(
                    model=model,
                    train_data=train_graphs,
                    val_data=val_data,
                    fanouts=args.fanouts,
                    batch_size=args.batch_size,
                    epochs=args.epochs,
                    lr=3e-3,
                    rank_weight=0.25,
                    patience=30,
                    seed=args.seed,
                    verbose=True,
                )
            else:
                hist = train_gnn(
                    model=model,
                    train_data=train_graphs,
                    val_data=val_data,
                    epochs=args.epochs,
                    lr=3e-3,
                    rank_weight=0.25,
                    patience=35,
                    seed=args.seed,
                    verbose=True,
                )
            histories[label] = hist

            suffix = "_mb" if args.minibatch else ""
            ckpt_path = save_checkpoint(
                model,
                ckpt_dir / f"gnn_{arch}_{args.target_mode}{suffix}.pt",
                metadata={
                    "target_mode": args.target_mode,
                    "bridge_weight": args.bridge_weight,
                    "minibatch": args.minibatch,
                    "fanouts": args.fanouts if args.minibatch else None,
                    "feature_names": test_data.feature_names,
                    "best_val_spearman": hist.best_val_spearman,
                },
            )
            size_kb = ckpt_path.stat().st_size / 1024.0
            print(f"Чекпоинт сохранён: {ckpt_path} ({size_kb:.1f} КБ)")

            # Замер времени инференса на CPU
            t_inf = time.perf_counter()
            if args.minibatch:
                preds = predict_criticality_minibatch(
                    model,
                    test_data,
                    adj=adj,
                    fanouts=args.fanouts,
                    batch_size=max(args.batch_size, 256),
                    seed=args.seed,
                )
            else:
                preds = predict_criticality(model, test_data)
            gnn_runtimes_ms[label] = (time.perf_counter() - t_inf) * 1000.0
            gnn_scores[label] = preds

            if args.mode == "transductive":
                mask = test_data.test_mask.numpy()
                metrics = evaluate_predictions(preds[mask], test_data.y.numpy()[mask], top_k_frac=0.05)
                split_name = "test_mask (20% узлов)"
            else:
                metrics = evaluate_predictions(preds, test_data.y.numpy(), top_k_frac=0.05)
                split_name = "весь новый граф (zero-shot)"

            print(
                f"{label} [{split_name}]: Spearman={metrics['spearman']:.4f} | "
                f"RMSE={metrics['rmse']:.4f} | Top-5% Recall={metrics['top_k_recall']:.3f} | "
                f"Инференс={gnn_runtimes_ms[label]:.2f} мс"
            )

    # 4. Классические методы центральности
    print("\n=== 4. Вычисление классических центральностей ===")
    baseline_scores, baseline_runtimes_ms = compute_all_baselines(graph, adj, seed=args.seed)
    for name, ms in baseline_runtimes_ms.items():
        print(f"  {name:<12}: {ms:.2f} мс")

    # 5. Вычислительный эксперимент по подавлению каскадов
    print("\n=== 5. Эксперимент по подавлению каскадов ===")
    all_scores = {**baseline_scores, **gnn_scores}
    all_runtimes = {**baseline_runtimes_ms, **gnn_runtimes_ms}
    if test_data.y is not None:
        all_scores["Oracle (Target)"] = test_data.y.numpy().astype(np.float64)
        all_runtimes["Oracle (Target)"] = 0.0

    unblocked_mean, unblocked_std, records = run_suppression_benchmark(
        adj=adj,
        method_scores=all_scores,
        method_runtimes_ms=all_runtimes,
        budgets=args.budgets,
        beta=beta,
        gamma=args.gamma,
        num_runs=args.eval_runs,
        seed=args.seed,
    )

    csv_path = print_and_save_results(unblocked_mean, unblocked_std, records, out_dir)

    # 6. Визуализация
    print("=== 6. Сохранение графиков и визуализации ===")
    plot_suppression_comparison(
        unblocked_mean, records, args.budgets, out_dir / "suppression_comparison.png"
    )
    if histories:
        plot_training_curves(histories, out_dir / "training_curves.png")
    if test_data.y is not None:
        plot_criticality_scatter(
            test_data.y.numpy(), gnn_scores, out_dir / "criticality_scatter.png"
        )

    best_key = "GNN-GAT" if "GNN-GAT" in gnn_scores else next(iter(gnn_scores))
    best_gnn_scores = gnn_scores[best_key]
    top_blocked_5pct = select_top_k_nodes(best_gnn_scores, max(args.budgets))
    html_path = export_pyvis_network(
        graph=graph,
        criticality_scores=best_gnn_scores,
        blocked_nodes=top_blocked_5pct,
        save_path=out_dir / "network_suppression.html",
    )

    print(f"Готово! Результаты сохранены в папку: {out_dir.resolve()}")
    print(f"  - Таблица:  {csv_path.name}")
    print("  - Графики:  suppression_comparison.png" + (", training_curves.png" if histories else "") + (", criticality_scatter.png" if test_data.y is not None else ""))
    if html_path is not None:
        print(f"  - Граф:     {html_path.name}")


if __name__ == "__main__":
    main()
