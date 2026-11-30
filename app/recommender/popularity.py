"""Popularidade ponderada: o ponto de partida para quem ainda não avaliou nada.

Ordenar só pela nota média favorece filmes com uma única nota 5. Ordenar só
pelo número de notas favorece filmes famosos e medianos. Combinamos os dois:

* **nota ponderada** (fórmula do IMDb): ``v/(v+m)·R + m/(v+m)·C``, em que ``R``
  é a média do filme, ``v`` o número de notas, ``C`` a média global e ``m`` o
  número de notas a partir do qual confiamos na média do filme;
* **volume**: ``log(1 + v)``.

Ambos são levados para [0, 1] e somados com o mesmo peso.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.recommender.item_index import ItemIndex


def minmax(values: np.ndarray) -> np.ndarray:
    """Escala para [0, 1]; vetor constante vira zeros."""
    if values.size == 0:
        return values
    low, high = float(values.min()), float(values.max())
    if high - low < 1e-12:
        return np.zeros_like(values, dtype=float)
    return (values - low) / (high - low)


class PopularityModel:
    def __init__(self, min_votes_quantile: float = 0.75) -> None:
        self.min_votes_quantile = min_votes_quantile
        self.scores: np.ndarray = np.zeros(0)
        self.counts: np.ndarray = np.zeros(0)
        self.means: np.ndarray = np.zeros(0)

    def fit(self, ratings: pd.DataFrame, item_index: ItemIndex) -> PopularityModel:
        n_items = len(item_index)
        self.counts = np.zeros(n_items)
        sums = np.zeros(n_items)
        known = ratings[ratings["item_id"].isin(item_index.ids)] if len(ratings) else ratings
        if not known.empty:
            positions = item_index.positions(known["item_id"].to_numpy())
            np.add.at(self.counts, positions, 1)
            np.add.at(sums, positions, known["rating"].to_numpy(dtype=float))

        rated = self.counts > 0
        self.means = np.divide(sums, self.counts, out=np.zeros(n_items), where=rated)
        if not rated.any():
            self.scores = np.zeros(n_items)
            return self

        global_mean = sums[rated].sum() / self.counts[rated].sum()
        m = max(1.0, float(np.quantile(self.counts[rated], self.min_votes_quantile)))
        weighted = np.where(
            rated,
            self.counts / (self.counts + m) * self.means + m / (self.counts + m) * global_mean,
            0.0,
        )
        quality = np.where(rated, minmax(np.where(rated, weighted, weighted[rated].min())), 0.0)
        volume = minmax(np.log1p(self.counts))
        self.scores = 0.5 * quality + 0.5 * volume
        return self

    def add_item(self) -> None:
        self.scores = np.append(self.scores, 0.0)
        self.counts = np.append(self.counts, 0.0)
        self.means = np.append(self.means, 0.0)
