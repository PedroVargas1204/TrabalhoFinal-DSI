"""Mapeamento entre IDs de item (do banco) e posições nas matrizes do modelo."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np


class ItemIndex:
    """Mantém a correspondência ``item_id`` <-> coluna/linha das matrizes.

    Todos os componentes do modelo (conteúdo, colaborativo, popularidade)
    compartilham o mesmo índice, então a posição ``i`` se refere ao mesmo
    item em qualquer vetor de pontuação.
    """

    def __init__(self, item_ids: Iterable[int] = ()) -> None:
        self._ids: list[int] = []
        self._positions: dict[int, int] = {}
        for item_id in item_ids:
            self.append(item_id)

    def __len__(self) -> int:
        return len(self._ids)

    def __contains__(self, item_id: object) -> bool:
        return item_id in self._positions

    def append(self, item_id: int) -> int:
        if item_id in self._positions:
            raise ValueError(f"Item {item_id} já está no índice")
        position = len(self._ids)
        self._ids.append(item_id)
        self._positions[item_id] = position
        return position

    def position(self, item_id: int) -> int:
        return self._positions[item_id]

    def positions(self, item_ids: Iterable[int]) -> np.ndarray:
        """Posições dos IDs informados (levanta ``KeyError`` se algum não existir)."""
        return np.fromiter((self._positions[i] for i in item_ids), dtype=np.int64)

    def item_id(self, position: int) -> int:
        return self._ids[position]

    @property
    def ids(self) -> np.ndarray:
        return np.asarray(self._ids, dtype=np.int64)
