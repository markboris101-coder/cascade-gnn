# Моделирование и подавление информационных каскадов в сложных сетях с использованием GNN

Исследовательский проект по Computer Science / Machine Learning: стохастическое моделирование распространения информации (SIR / Independent Cascade) на разреженных матрицах, обучение графовых нейронных сетей (**GCN**, **GAT**, **GraphSAGE** с mini-batch сэмплированием) для предсказания критичности блокировки вершин и сравнение с классическими методами теории графов на реальных сетях **Stanford SNAP**.

## Ключевые результаты (zero-shot на реальных сетях SNAP)

Обученные **исключительно на синтетических графах** ($N = 600$) компактные модели весом **68–117 КБ** переносятся zero-shot без переобучения на реальные сети в тысячи вершин:

- **Stanford SNAP ego-Facebook** ($N = 4039, |E| = 88\,234$, IC $\beta = 0.04$):
  - при бюджете **1%** (40 узлов): `GNN-GCN` подавляет каскад на **−58.5%** против **−27.1%** у `Degree`, **−26.9%** у `PageRank` и **−7.3%** у `Eigenvector`, работая за **50 мс** (**в 100× быстрее** `Betweenness`).
- **Stanford SNAP ego-Facebook в режиме SIR** ($\beta = 0.025, \gamma = 0.5$):
  - при бюджете **5%** обе графовые нейросети (`GNN-GCN`: **−80.6%**, `GNN-GAT`: **−80.4%**) **превзошли даже `Betweenness` (−79.7%)** при ускорении в **65–90×**.
- **Stanford SNAP `ca-GrQc`** (сеть научных соавторств, $N = 5242, |E| = 14\,484$):
  - при бюджете **2%**: `GNN-GCN` подавляет каскад на **−78.0%** против **−31.3%** у `Degree` (**в 2.5× эффективнее**), работая за **12.35 мс** (**в 274× быстрее** `Betweenness`).

Подробный разбор всех математических наблюдений и экспериментов собран в [RESEARCH_NOTES.md](RESEARCH_NOTES.md).

## Структура проекта

- `src/graph_loader.py` — загрузка графов (Stanford SNAP `.txt`/`.txt.gz`, Барабаши–Альберт, Karate Club), разреженная матрица смежности $A$ (CSR) и симметрично нормированный лапласиан $L_{\text{sym}} = I - D^{-1/2} A D^{-1/2}$.
- `src/simulator.py` — батч-векторизованный симулятор SIR / Independent Cascade через матричное произведение $K^{(t)} = A X^{(t)}$ и $p = 1 - (1 - \beta)^K$.
- `src/dataset.py` — спектральный радиус $\lambda_{\max}(A)$, 8 масштабно-инвариантных структурных признаков (включая эффективный размер Бёрта $E_i = d_i - 2t_i/d_i$ и потенциал моста), генератор разнообразных модульных графов и гибридный таргет блокировки.
- `src/sampler.py` — векторизованный `CSRNeighborSampler` (Message Flow Graph) для mini-batch обучения и инференса без сторонних C++-расширений.
- `src/model.py` — `CriticalityGNN` (`gcn`, `gat`, `sage`), top-weighted pairwise ranking loss, full-batch и mini-batch обучение, сохранение/загрузка `.pt` чекпоинтов.
- `src/baselines.py` — классические методы (`Random`, `Degree`, `Eigenvector`, `PageRank`, `Betweenness`) с замером времени.
- `src/experiment.py` — бенчмарк подавления каскадов (бюджеты 1%, 2%, 5%), CSV-отчёты, графики Matplotlib и интерактивная HTML-визуализация PyVis.
- `main.py` — единая CLI-точка входа для обучения, тестирования и генерации графиков.
- `app.py` и `web/` — интерактивный веб-дашборд **CascadeGNN Lab** (HTML5 Canvas 60 FPS, живое обучение GNN по эпохам через SSE, пошаговая анимация каскадов фейков/вирусов и карточки пользователей).

## Установка и запуск

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Примеры команд

1. **Обучить модели (GCN, GAT) на синтетике, сохранить `.pt` и протестировать zero-shot на Facebook:**
```powershell
.\.venv\Scripts\python.exe main.py --mode inductive --source snap --snap-path data/facebook_combined.txt.gz --archs gcn gat --target-mode blocking --beta 0.04 --output-dir results_facebook_blocking
```

2. **Обучить Mini-Batch GraphSAGE с сэмплированием окрестностей (`fanouts=[15, 10, 5]`):**
```powershell
.\.venv\Scripts\python.exe main.py --mode inductive --source snap --snap-path data/facebook_combined.txt.gz --archs sage --minibatch --batch-size 128 --fanouts 15 10 5 --beta 0.04 --output-dir results_facebook_sage_mb
```

3. **Мгновенный zero-shot запуск уже обученных чекпоинтов (без переобучения) на новой сети в режиме SIR:**
```powershell
.\.venv\Scripts\python.exe main.py --source snap --snap-path data/facebook_combined.txt.gz --load-checkpoint checkpoints/gnn_gcn_blocking.pt checkpoints/gnn_gat_blocking.pt --beta 0.025 --gamma 0.5 --output-dir results_facebook_sir
```

4. **Запуск интерактивного веб-интерфейса CascadeGNN Lab:**
```powershell
.\.venv\Scripts\python.exe app.py --port 8000
```
После запуска открыть в браузере `http://127.0.0.1:8000` (доступны выбор сетей, живое обучение GCN/GAT/GraphSAGE с обновлением тепловой карты рисков, карточки пользователей и пошаговая анимация каскадов).
