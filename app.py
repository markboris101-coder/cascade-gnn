"""Интерактивный веб-интерфейс CascadeGNN Lab (stdlib HTTP + SSE + PyTorch GNN).

Запуск:
    .\.venv\Scripts\python.exe app.py --port 8000
Затем открыть в браузере: http://127.0.0.1:8000
"""

import argparse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import networkx as nx
import numpy as np
import scipy.sparse as sp
import torch

from src.baselines import compute_all_baselines, select_top_k_nodes
from src.dataset import (
    _generate_multi_ego_graph,
    build_pyg_data,
    compute_spectral_radius,
    extract_node_features,
    suggest_epidemic_beta,
)
from src.graph_loader import (
    generate_barabasi_albert,
    graph_to_sparse_adj,
    load_snap_edgelist,
)
from src.model import (
    CriticalityGNN,
    combined_criticality_loss,
    evaluate_predictions,
    load_checkpoint,
    predict_criticality,
    predict_criticality_minibatch,
)

ROOT_DIR = Path(__file__).resolve().parent
WEB_DIR = ROOT_DIR / "web"
DATA_DIR = ROOT_DIR / "data"
CKPT_DIR = ROOT_DIR / "checkpoints"


def _normalize_01(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if hi - lo < 1e-12:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - lo) / (hi - lo)


def _load_facebook_subgraph(target_nodes: int = 360, seed: int = 42) -> nx.Graph:
    """Извлекает связный многокластерный подграф реального SNAP Facebook для 60 FPS в браузере."""
    fb_path = DATA_DIR / "facebook_combined.txt.gz"
    if not fb_path.exists():
        return _generate_multi_ego_graph(n_nodes=260, seed=seed)

    full_g = load_snap_edgelist(fb_path)
    # Берём несколько реальных мостовых вершин с высокой степенью из разных сообществ и расширяем BFS
    deg_sorted = sorted(full_g.degree(), key=lambda x: x[1], reverse=True)
    # Выбираем несколько разнесённых центров сообществ (не смежных напрямую, где возможно)
    seeds: List[int] = []
    for u, _ in deg_sorted:
        if all(not full_g.has_edge(u, s) for s in seeds):
            seeds.append(u)
        if len(seeds) >= 4:
            break

    selected = set(seeds)
    frontier = list(seeds)
    rng = np.random.default_rng(seed)

    while len(selected) < target_nodes and frontier:
        next_frontier = []
        rng.shuffle(frontier)
        for u in frontier:
            nbrs = list(full_g.neighbors(u))
            rng.shuffle(nbrs)
            for v in nbrs[:12]:
                if v not in selected:
                    selected.add(v)
                    next_frontier.append(v)
                    if len(selected) >= target_nodes:
                        break
            if len(selected) >= target_nodes:
                break
        frontier = next_frontier

    sub = full_g.subgraph(selected).copy()
    # Берём крупнейшую связную компоненту
    largest_cc = max(nx.connected_components(sub), key=len)
    sub = sub.subgraph(largest_cc).copy()
    sub.remove_edges_from(nx.selfloop_edges(sub))
    return nx.convert_node_labels_to_integers(sub, ordering="sorted")


def _compute_layout(graph: nx.Graph, seed: int = 42) -> np.ndarray:
    """Вычисляет аккуратные 2D-координаты в [-1, 1]^2 с хорошим разделением сообществ."""
    n = graph.number_of_nodes()
    k = 1.6 / np.sqrt(max(n, 1))
    iterations = 75 if n <= 400 else 45
    pos_dict = nx.spring_layout(graph, k=k, iterations=iterations, seed=seed)
    nodes = sorted(graph.nodes())
    coords = np.array([pos_dict[u] for u in nodes], dtype=np.float64)
    # Нормализуем координаты к [-0.95, 0.95] с сохранением пропорций
    center = (coords.max(axis=0) + coords.min(axis=0)) / 2.0
    coords -= center
    span = float(np.max(np.abs(coords)))
    if span > 1e-8:
        coords = coords / span * 0.94
    return coords


def _simulate_step_by_step(
    adj: sp.csr_matrix,
    seed_nodes: List[int],
    blocked_nodes: List[int],
    beta: float,
    gamma: float,
    max_steps: int = 60,
    seed: int = 42,
) -> Dict[str, Any]:
    """Запускает одну воспроизводимую пошаговую симуляцию SIR / IC с полным трейсом волн."""
    rng = np.random.default_rng(seed)
    n = adj.shape[0]

    blocked = np.zeros(n, dtype=bool)
    if blocked_nodes:
        blocked[np.asarray(blocked_nodes, dtype=np.int64)] = True

    infected = np.zeros(n, dtype=bool)
    valid_seeds = [int(u) for u in seed_nodes if 0 <= int(u) < n and not blocked[int(u)]]
    if valid_seeds:
        infected[valid_seeds] = True

    susceptible = (~blocked) & (~infected)
    recovered = np.zeros(n, dtype=bool)

    frames: List[Dict[str, Any]] = []
    frames.append(
        {
            "t": 0,
            "infected": np.flatnonzero(infected).tolist(),
            "newly_infected": np.flatnonzero(infected).tolist(),
            "recovered": [],
            "active_edges": [],
            "s_count": int(susceptible.sum()),
            "i_count": int(infected.sum()),
            "r_count": 0,
            "cum_infected": int(infected.sum()),
        }
    )

    ever_infected = infected.copy()
    indptr = adj.indptr
    indices = adj.indices

    for step in range(1, max_steps + 1):
        if not np.any(infected):
            break

        active_idx = np.flatnonzero(infected)
        newly = np.zeros(n, dtype=bool)
        active_edges: List[List[int]] = []

        # Поребровая стохастическая передача (для точной визуализации путей заражения!)
        for u in active_idx:
            nbrs = indices[indptr[u] : indptr[u + 1]]
            susc_nbrs = nbrs[susceptible[nbrs]]
            if len(susc_nbrs) == 0:
                continue
            draws = rng.random(len(susc_nbrs))
            hit = susc_nbrs[draws < beta]
            for v in hit:
                if not newly[v]:
                    newly[v] = True
                    active_edges.append([int(u), int(v)])

        # Переход I -> R
        if gamma >= 1.0:
            still_inf = np.zeros(n, dtype=bool)
        else:
            rec_draw = rng.random(n)
            still_inf = infected & (rec_draw >= gamma)

        newly_recovered = infected & (~still_inf)
        recovered |= newly_recovered
        infected = still_inf | newly
        susceptible &= ~newly
        ever_infected |= newly

        frames.append(
            {
                "t": step,
                "infected": np.flatnonzero(infected).tolist(),
                "newly_infected": np.flatnonzero(newly).tolist(),
                "recovered": np.flatnonzero(recovered).tolist(),
                "active_edges": active_edges,
                "s_count": int(susceptible.sum()),
                "i_count": int(infected.sum()),
                "r_count": int(recovered.sum()),
                "cum_infected": int(ever_infected.sum()),
            }
        )

    return {
        "frames": frames,
        "total_infected": int(ever_infected.sum()),
        "infected_pct": round(float(ever_infected.sum()) / float(n) * 100.0, 2),
        "steps": len(frames) - 1,
    }


class CascadeSession:
    """Хранит активный граф, признаки, скоры всех стратегий и потокобезопасное состояние."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.graph_key: str = "modular"
        self.graph: nx.Graph = nx.Graph()
        self.adj: sp.csr_matrix = sp.csr_matrix((0, 0))
        self.coords: np.ndarray = np.zeros((0, 2))
        self.data = None
        self.node_stats: List[Dict[str, Any]] = []
        self.edges: List[List[int]] = []
        self.scores: Dict[str, np.ndarray] = {}
        self.scores_norm: Dict[str, np.ndarray] = {}
        self.runtimes_ms: Dict[str, float] = {}
        self.lambda_max: float = 1.0
        self.beta_c: float = 0.1
        self.default_beta: float = 0.2
        self.load_graph("modular", seed=42)

    def load_graph(self, graph_key: str = "modular", seed: int = 42) -> Dict[str, Any]:
        if graph_key == "modular":
            g = _generate_multi_ego_graph(n_nodes=240, seed=seed)
        elif graph_key == "facebook_sub":
            g = _load_facebook_subgraph(target_nodes=340, seed=seed)
        elif graph_key == "ba":
            g = generate_barabasi_albert(n=240, m=3, seed=seed)
        elif graph_key == "karate":
            g = nx.karate_club_graph()
        else:
            raise ValueError(f"Неизвестный граф: {graph_key}")

        adj = graph_to_sparse_adj(g)
        coords = _compute_layout(g, seed=seed)
        lambda_max = compute_spectral_radius(adj)
        beta_c = 1.0 / lambda_max if lambda_max > 0 else 0.1
        default_beta = suggest_epidemic_beta(adj, gamma=1.0, supercritical_factor=2.8)
        if graph_key == "facebook_sub":
            default_beta = float(np.clip(default_beta, 0.04, 0.14))

        # Сырые структурные метрики для карточки пользователя
        raw_feats, _ = extract_node_features(g, adj, normalize=False)
        deg = np.asarray(adj.sum(axis=1)).ravel()
        core_dict = nx.core_number(g)
        nodes_sorted = sorted(g.nodes())

        node_stats: List[Dict[str, Any]] = []
        for idx, u in enumerate(nodes_sorted):
            # raw_feats: [log_deg, bridge_potential, log_eff_size, local_hub_ratio, mean_nbr, two_hop, clustering, log_k_core]
            eff_size = float(np.expm1(raw_feats[idx, 2]))
            clustering = float(raw_feats[idx, 6])
            node_stats.append(
                {
                    "id": int(u),
                    "x": round(float(coords[idx, 0]), 4),
                    "y": round(float(coords[idx, 1]), 4),
                    "degree": int(deg[idx]),
                    "clustering": round(clustering, 3),
                    "effective_size": round(eff_size, 1),
                    "k_core": int(core_dict[u]),
                }
            )

        edges = [[int(u), int(v)] for u, v in g.edges()]

        # PyG Data без Монте-Карло (мгновенно!)
        pyg_data = build_pyg_data(
            graph=g,
            adj=adj,
            beta=default_beta,
            gamma=1.0,
            seed=seed,
            compute_targets=False,
        )

        # Классические центральности
        scores, runtimes = compute_all_baselines(g, adj, seed=seed)

        # Zero-shot предсказания из сохранённых .pt чекпоинтов!
        ckpt_specs = [
            ("GNN-GCN", CKPT_DIR / "gnn_gcn_blocking.pt", False),
            ("GNN-GAT", CKPT_DIR / "gnn_gat_blocking.pt", False),
            ("GNN-SAGE", CKPT_DIR / "gnn_sage_blocking_mb.pt", True),
        ]
        for label, ckpt_path, use_mb in ckpt_specs:
            if ckpt_path.exists():
                try:
                    model, _ = load_checkpoint(ckpt_path)
                    if model.in_channels == pyg_data.x.shape[1]:
                        t0 = time.perf_counter()
                        if use_mb:
                            pred = predict_criticality_minibatch(
                                model, pyg_data, adj=adj, fanouts=(15, 10, 5), batch_size=128, seed=seed
                            )
                        else:
                            pred = predict_criticality(model, pyg_data)
                        runtimes[label] = (time.perf_counter() - t0) * 1000.0
                        scores[label] = pred.astype(np.float64)
                except Exception as exc:
                    print(f"[warn] Не удалось загрузить {ckpt_path.name}: {exc}")

        scores_norm = {k: _normalize_01(v) for k, v in scores.items()}

        with self.lock:
            self.graph_key = graph_key
            self.graph = g
            self.adj = adj
            self.coords = coords
            self.data = pyg_data
            self.node_stats = node_stats
            self.edges = edges
            self.scores = scores
            self.scores_norm = scores_norm
            self.runtimes_ms = runtimes
            self.lambda_max = float(lambda_max)
            self.beta_c = float(beta_c)
            self.default_beta = float(default_beta)

        return self.get_graph_payload()

    def get_graph_payload(self) -> Dict[str, Any]:
        with self.lock:
            return {
                "graph_key": self.graph_key,
                "num_nodes": self.graph.number_of_nodes(),
                "num_edges": self.graph.number_of_edges(),
                "lambda_max": round(self.lambda_max, 2),
                "beta_c": round(self.beta_c, 4),
                "default_beta": round(self.default_beta, 3),
                "nodes": self.node_stats,
                "edges": self.edges,
                "strategies": list(self.scores.keys()),
                "scores": {
                    k: [round(float(x), 4) for x in v] for k, v in self.scores_norm.items()
                },
                "runtimes_ms": {k: round(float(v), 2) for k, v in self.runtimes_ms.items()},
            }

    def get_blocked_nodes(
        self, strategy: str, budget_pct: float, manual_blocked: Optional[List[int]] = None
    ) -> List[int]:
        with self.lock:
            n = self.graph.number_of_nodes()
            blocked_set = set(int(u) for u in (manual_blocked or []) if 0 <= int(u) < n)
            if strategy != "None" and strategy in self.scores and budget_pct > 0:
                auto_nodes = select_top_k_nodes(self.scores[strategy], budget_pct / 100.0)
                blocked_set.update(int(u) for u in auto_nodes.tolist())
            return sorted(blocked_set)

    def simulate_comparison(
        self,
        strategy: str,
        budget_pct: float,
        beta: float,
        gamma: float,
        seed_nodes: Optional[List[int]] = None,
        manual_blocked: Optional[List[int]] = None,
        compare_strategy: Optional[str] = None,
        sim_seed: Optional[int] = None,
    ) -> Dict[str, Any]:
        with self.lock:
            adj = self.adj
            n = self.graph.number_of_nodes()

        run_seed = int(sim_seed if sim_seed is not None else np.random.default_rng().integers(1, 100000))
        blocked = self.get_blocked_nodes(strategy, budget_pct, manual_blocked)

        if not seed_nodes:
            rng = np.random.default_rng(run_seed)
            blocked_set = set(blocked)
            candidates = [i for i in range(n) if i not in blocked_set]
            if not candidates:
                candidates = list(range(n))
            # Выбираем 2 стартовых узла, чтобы каскад был наглядным и стабильным
            k_seeds = min(2, len(candidates))
            chosen = rng.choice(candidates, size=k_seeds, replace=False).tolist()
            seed_nodes = [int(x) for x in chosen]

        protected = _simulate_step_by_step(
            adj=adj,
            seed_nodes=seed_nodes,
            blocked_nodes=blocked,
            beta=beta,
            gamma=gamma,
            seed=run_seed,
        )
        unprotected = _simulate_step_by_step(
            adj=adj,
            seed_nodes=seed_nodes,
            blocked_nodes=[],
            beta=beta,
            gamma=gamma,
            seed=run_seed,
        )

        # Быстрая статистика по 60 прогонам Монте-Карло для точного среднего % подавления
        from src.simulator import evaluate_suppression

        mc_unblocked, _ = evaluate_suppression(
            adj, [], beta=beta, gamma=gamma, num_runs=80, num_seeds=len(seed_nodes), seed=42
        )
        mc_protected, _ = evaluate_suppression(
            adj, blocked, beta=beta, gamma=gamma, num_runs=80, num_seeds=len(seed_nodes), seed=42
        )
        mc_reduction = (
            (mc_unblocked - mc_protected) / mc_unblocked * 100.0 if mc_unblocked > 1e-9 else 0.0
        )

        result: Dict[str, Any] = {
            "seed_nodes": seed_nodes,
            "blocked_nodes": blocked,
            "strategy": strategy,
            "budget_pct": budget_pct,
            "beta": beta,
            "gamma": gamma,
            "sim_seed": run_seed,
            "protected": protected,
            "unprotected": unprotected,
            "mc_unblocked_pct": round(mc_unblocked * 100.0, 2),
            "mc_protected_pct": round(mc_protected * 100.0, 2),
            "mc_reduction_pct": round(mc_reduction, 1),
        }

        if compare_strategy:
            cmp_blocked = self.get_blocked_nodes(compare_strategy, budget_pct, None)
            mc_cmp, _ = evaluate_suppression(
                adj, cmp_blocked, beta=beta, gamma=gamma, num_runs=80, num_seeds=len(seed_nodes), seed=42
            )
            cmp_reduction = (
                (mc_unblocked - mc_cmp) / mc_unblocked * 100.0 if mc_unblocked > 1e-9 else 0.0
            )
            cmp_sim = _simulate_step_by_step(
                adj=adj,
                seed_nodes=seed_nodes,
                blocked_nodes=cmp_blocked,
                beta=beta,
                gamma=gamma,
                seed=run_seed,
            )
            result["comparison"] = {
                "strategy": compare_strategy,
                "blocked_nodes": cmp_blocked,
                "total_infected": cmp_sim["total_infected"],
                "infected_pct": cmp_sim["infected_pct"],
                "mc_protected_pct": round(mc_cmp * 100.0, 2),
                "mc_reduction_pct": round(cmp_reduction, 1),
            }

        return result


SESSION = CascadeSession()


class DashboardHandler(BaseHTTPRequestHandler):
    """Обработчик HTTP и SSE-потоков для CascadeGNN Lab."""

    def log_message(self, format: str, *args: Any) -> None:
        # Тихий лог в консоль, только ключевые запросы
        pass

    def _send_json(self, payload: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/state":
            self._send_json(SESSION.get_graph_payload())
            return

        if path == "/api/train_stream":
            self._handle_train_stream(parse_qs(parsed.query))
            return

        # Статические файлы из web/
        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        file_path = (WEB_DIR / rel).resolve()
        if not str(file_path).startswith(str(WEB_DIR.resolve())) or not file_path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
            return

        ctype, _ = mimetypes.guess_type(str(file_path))
        content = file_path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{ctype or 'application/octet-stream'}; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_json_body()
            if path == "/api/load_graph":
                graph_key = str(body.get("graph_key", "modular"))
                seed = int(body.get("seed", 42))
                payload = SESSION.load_graph(graph_key=graph_key, seed=seed)
                self._send_json(payload)
                return

            if path == "/api/simulate":
                payload = SESSION.simulate_comparison(
                    strategy=str(body.get("strategy", "GNN-GCN")),
                    budget_pct=float(body.get("budget_pct", 3.0)),
                    beta=float(body.get("beta", SESSION.default_beta)),
                    gamma=float(body.get("gamma", 1.0)),
                    seed_nodes=body.get("seed_nodes"),
                    manual_blocked=body.get("manual_blocked"),
                    compare_strategy=body.get("compare_strategy"),
                    sim_seed=body.get("sim_seed"),
                )
                self._send_json(payload)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Unknown API endpoint")
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    def _handle_train_stream(self, query: Dict[str, List[str]]) -> None:
        """Стримит обучение GNN по эпохам (SSE) с живыми предсказаниями рисков на графе."""
        arch = query.get("arch", ["gcn"])[0]
        if arch not in ("gcn", "gat", "sage"):
            arch = "gcn"
        epochs = max(10, min(120, int(query.get("epochs", ["50"])[0])))
        lr = float(query.get("lr", ["0.005"])[0])

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        def emit(event_name: str, data: Dict[str, Any]) -> None:
            msg = f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
            self.wfile.write(msg.encode("utf-8"))
            self.wfile.flush()

        try:
            with SESSION.lock:
                g = SESSION.graph
                adj = SESSION.adj
                beta = SESSION.default_beta

            emit("status", {"message": "Генерация разметки критичности (Монте-Карло + мосты)..."})
            train_data = build_pyg_data(
                graph=g,
                adj=adj,
                beta=beta,
                gamma=1.0,
                num_trials=20,
                seed=42,
                compute_targets=True,
                target_mode="blocking",
                bridge_weight=0.75,
            )

            torch.manual_seed(int(time.time()) % 10000)
            model = CriticalityGNN(
                in_channels=train_data.x.shape[1],
                hidden_dim=64,
                num_layers=3,
                arch=arch,
                heads=4,
                dropout=0.15,
            )
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            train_mask = train_data.train_mask
            val_mask = train_data.val_mask
            y_val_np = train_data.y[val_mask].numpy()

            emit("status", {"message": f"Обучение {arch.upper()} ({epochs} эпох)..."})

            t_start = time.perf_counter()
            last_preds = np.zeros(train_data.x.shape[0], dtype=np.float32)

            for epoch in range(1, epochs + 1):
                model.train()
                optimizer.zero_grad()
                preds = model(train_data.x, train_data.edge_index)
                loss = combined_criticality_loss(
                    preds[train_mask], train_data.y[train_mask], rank_weight=0.25
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()

                model.eval()
                with torch.no_grad():
                    t_inf0 = time.perf_counter()
                    eval_preds = model(train_data.x, train_data.edge_index)
                    inf_ms = (time.perf_counter() - t_inf0) * 1000.0
                    val_loss = float(
                        combined_criticality_loss(
                            eval_preds[val_mask], train_data.y[val_mask], rank_weight=0.25
                        ).item()
                    )
                    last_preds = eval_preds.cpu().numpy()

                metrics = evaluate_predictions(last_preds[val_mask.numpy()], y_val_np, top_k_frac=0.05)
                norm_scores = _normalize_01(last_preds)

                emit(
                    "epoch",
                    {
                        "epoch": epoch,
                        "total_epochs": epochs,
                        "train_loss": round(float(loss.item()), 4),
                        "val_loss": round(val_loss, 4),
                        "spearman": round(metrics["spearman"], 4),
                        "top5_recall": round(metrics["top_k_recall"], 3),
                        "inf_ms": round(inf_ms, 2),
                        "scores": [round(float(x), 4) for x in norm_scores],
                    },
                )
                # Лёгкая пауза, чтобы визуально было видно эволюцию тепловой карты
                time.sleep(0.035)

            elapsed = time.perf_counter() - t_start
            live_label = f"GNN-Live ({arch.upper()})"
            norm_final = _normalize_01(last_preds)
            with SESSION.lock:
                SESSION.scores[live_label] = last_preds.astype(np.float64)
                SESSION.scores_norm[live_label] = norm_final
                SESSION.runtimes_ms[live_label] = round(inf_ms, 2)

            emit(
                "done",
                {
                    "strategy": live_label,
                    "elapsed_sec": round(elapsed, 2),
                    "inf_ms": round(inf_ms, 2),
                    "scores": [round(float(x), 4) for x in norm_final],
                    "strategies": list(SESSION.scores.keys()),
                    "runtimes_ms": {k: round(float(v), 2) for k, v in SESSION.runtimes_ms.items()},
                },
            )
        except (BrokenPipeError, ConnectionResetError):
            return
        except Exception as exc:
            try:
                emit("error", {"message": str(exc)})
            except Exception:
                pass


def main() -> None:
    parser = argparse.ArgumentParser(description="CascadeGNN Lab Web Dashboard")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    print(f"CascadeGNN Lab запущен: http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nОстановка сервера...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
