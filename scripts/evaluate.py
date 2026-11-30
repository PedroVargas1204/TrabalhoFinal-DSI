"""Avaliação offline das estratégias de recomendação no MovieLens.

Protocolo
---------
* Para cada usuário, 20% das notas (aleatórias) vão para teste; o resto é treino.
* O modelo é treinado só com o treino.
* Para cada usuário, pedimos o top-N entre os itens que ele **não** avaliou no
  treino. São relevantes os itens do teste com nota >= 4.
* Métricas: Precision@N, Recall@N, NDCG@N, HitRate@N e cobertura de catálogo.
* Cenário "cold start": o perfil do usuário usa apenas 5 notas do treino,
  simulando alguém que acabou de se cadastrar.

Uso:
    python -m scripts.evaluate                    # tabela de resultados
    python -m scripts.evaluate --tune             # busca de hiperparâmetros (seed de validação)
    python -m scripts.evaluate --output docs/avaliacao.md
"""

from __future__ import annotations

import argparse
import itertools
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.dataset import load_movielens  # noqa: E402
from app.recommender import EngineConfig, RecommenderEngine, Strategy, UserProfile  # noqa: E402

RELEVANT = 4.0


@dataclass
class Scores:
    precision: float
    recall: float
    ndcg: float
    hit_rate: float
    coverage: float
    users: int


def split(ratings: pd.DataFrame, test_fraction: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    mask = rng.random(len(ratings)) < test_fraction
    return ratings[~mask], ratings[mask]


def ndcg_at_k(hits: np.ndarray, n_relevant: int) -> float:
    discounts = 1.0 / np.log2(np.arange(2, len(hits) + 2))
    dcg = float((hits * discounts).sum())
    ideal = float(discounts[: min(n_relevant, len(hits))].sum())
    return dcg / ideal if ideal > 0 else 0.0


def evaluate(
    engine: RecommenderEngine,
    train: pd.DataFrame,
    test: pd.DataFrame,
    strategy: Strategy,
    k: int,
    profile_size: int | None,
    seed: int,
) -> Scores:
    rng = np.random.default_rng(seed)
    relevant_by_user = test[test["rating"] >= RELEVANT].groupby("user_id")["item_id"].agg(set)
    train_by_user = {u: g for u, g in train.groupby("user_id")}
    precisions, recalls, ndcgs, hits_any = [], [], [], []
    recommended: set[int] = set()

    for user_id, relevant in relevant_by_user.items():
        history = train_by_user.get(user_id)
        if history is None:
            continue
        if profile_size is not None and len(history) > profile_size:
            history = history.iloc[rng.choice(len(history), profile_size, replace=False)]
        profile = UserProfile(ratings=dict(zip(history["item_id"], history["rating"], strict=True)))
        recs = [r.item_id for r in engine.recommend(profile, n=k, strategy=strategy)]
        hits = np.array([item in relevant for item in recs], dtype=float)
        recommended.update(recs)
        precisions.append(hits.sum() / k)
        recalls.append(hits.sum() / len(relevant))
        ndcgs.append(ndcg_at_k(hits, len(relevant)))
        hits_any.append(float(hits.any()))

    return Scores(
        precision=float(np.mean(precisions)),
        recall=float(np.mean(recalls)),
        ndcg=float(np.mean(ndcgs)),
        hit_rate=float(np.mean(hits_any)),
        coverage=len(recommended) / len(engine.index),
        users=len(precisions),
    )


def run_table(data, config: EngineConfig, k: int, seed: int) -> str:
    train, test = split(data.ratings, 0.2, seed)
    engine = RecommenderEngine(config).fit(data.item_records(), train)
    lines = [
        f"| Cenário | Estratégia | Precision@{k} | Recall@{k} | NDCG@{k} | HitRate@{k} | Cobertura |",
        "|---|---|---|---|---|---|---|",
    ]
    for scenario, profile_size in (("Histórico completo", None), ("Cold start (5 notas)", 5)):
        for strategy in Strategy:
            t0 = time.perf_counter()
            s = evaluate(engine, train, test, strategy, k, profile_size, seed)
            print(f"{scenario:22} {strategy.value:14} ndcg={s.ndcg:.4f} ({time.perf_counter() - t0:.1f}s)")
            lines.append(
                f"| {scenario} | {strategy.value} | {s.precision:.4f} | {s.recall:.4f} | "
                f"{s.ndcg:.4f} | {s.hit_rate:.4f} | {s.coverage:.1%} |"
            )
    return "\n".join(lines)


def tune(data, base: EngineConfig, k: int, seed: int) -> EngineConfig:
    """Busca em grade usando um split de validação (seed diferente do relatório)."""
    train, test = split(data.ratings, 0.2, seed)
    items = data.item_records()
    best: tuple[float, EngineConfig] | None = None
    grid = itertools.product([20, 50, 100], [5.0, 10.0, 20.0], [0.1, 0.3, 0.5, 0.7])
    for components, hybrid_k, pop in grid:
        config = replace(base, cf_components=components, hybrid_k=hybrid_k, popularity_weight=pop)
        engine = RecommenderEngine(config).fit(items, train)
        full = evaluate(engine, train, test, Strategy.HYBRID, k, None, seed)
        cold = evaluate(engine, train, test, Strategy.HYBRID, k, 5, seed)
        objective = (full.ndcg + cold.ndcg) / 2
        print(
            f"fatores={components:3} K={hybrid_k:5} pop={pop:.1f} -> ndcg completo={full.ndcg:.4f} "
            f"cold={cold.ndcg:.4f} média={objective:.4f} cobertura={full.coverage:.1%}"
        )
        if best is None or objective > best[0]:
            best = (objective, config)
    assert best is not None
    print(f"\nMelhor configuração por NDCG: {best[1]}")
    print("Atenção: NDCG offline favorece itens populares; confira a cobertura antes de adotar.")
    return best[1]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "ml-latest-small"))
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tune", action="store_true", help="busca de hiperparâmetros (seed 7)")
    parser.add_argument("--output", help="salva a tabela em Markdown neste arquivo")
    args = parser.parse_args()

    data = load_movielens(args.data_dir)
    config = EngineConfig()
    if args.tune:
        config = tune(data, config, args.k, seed=7)
    table = run_table(data, config, args.k, args.seed)
    print("\n" + table)
    if args.output:
        header = (
            "# Resultados da avaliação offline\n\n"
            "Arquivo gerado por `python -m scripts.evaluate --output docs/avaliacao.md`. "
            "A análise está em [modelo.md](modelo.md#5-avaliação).\n\n"
            f"* Dataset: `{Path(args.data_dir).name}` ({len(data.ratings)} notas)\n"
            f"* Split: 80% treino / 20% teste por nota, seed {args.seed}; relevante = nota >= {RELEVANT}\n"
            f"* Configuração: `{config}`\n\n"
        )
        Path(args.output).write_text(header + table + "\n", encoding="utf-8")
        print(f"\nTabela salva em {args.output}")


if __name__ == "__main__":
    main()
