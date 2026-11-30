"""Leitura dos arquivos CSV do MovieLens (formato ``ml-latest-small``).

Usado tanto para popular o banco na primeira execução (``app.seed``) quanto
pelo script de avaliação offline, que treina direto a partir dos CSVs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from app.recommender.types import NO_GENRE, ItemRecord

_YEAR = re.compile(r"\((\d{4})\)\s*$")


@dataclass(frozen=True)
class MovieLensData:
    movies: pd.DataFrame  # item_id, title, year, genres (lista), tags (lista)
    ratings: pd.DataFrame  # user_id, item_id, rating, timestamp

    def item_records(self) -> list[ItemRecord]:
        return [
            ItemRecord(
                item_id=int(row.item_id),
                title=row.title,
                genres=tuple(row.genres),
                tags=tuple(row.tags),
                year=None if pd.isna(row.year) else int(row.year),
            )
            for row in self.movies.itertuples(index=False)
        ]


def parse_year(title: str) -> int | None:
    match = _YEAR.search(title)
    return int(match.group(1)) if match else None


def split_genres(raw: str) -> list[str]:
    return [g for g in str(raw).split("|") if g and g != NO_GENRE]


def load_movielens(data_dir: str | Path, max_tags_per_item: int = 20) -> MovieLensData:
    """Lê ``movies.csv``, ``ratings.csv`` e (opcional) ``tags.csv``."""
    data_dir = Path(data_dir)
    movies = pd.read_csv(data_dir / "movies.csv")
    ratings = pd.read_csv(data_dir / "ratings.csv")

    movies = movies.rename(columns={"movieId": "item_id"})
    movies["year"] = movies["title"].map(parse_year).astype("Int64")
    movies["genres"] = movies["genres"].map(split_genres)
    movies["tags"] = movies["item_id"].map(_load_tags(data_dir, max_tags_per_item))
    movies["tags"] = movies["tags"].map(lambda t: t if isinstance(t, list) else [])

    ratings = ratings.rename(columns={"userId": "user_id", "movieId": "item_id"})
    return MovieLensData(
        movies=movies[["item_id", "title", "year", "genres", "tags"]],
        ratings=ratings[["user_id", "item_id", "rating", "timestamp"]],
    )


def _load_tags(data_dir: Path, max_tags: int) -> dict[int, list[str]]:
    """Agrupa as tags por filme, mantendo as mais frequentes (minúsculas, sem duplicatas)."""
    path = data_dir / "tags.csv"
    if not path.exists():
        return {}
    tags = pd.read_csv(path)
    tags["tag"] = tags["tag"].astype(str).str.strip().str.lower()
    tags = tags[tags["tag"] != ""]
    counts = tags.groupby(["movieId", "tag"]).size().reset_index(name="n")
    counts = counts.sort_values(["movieId", "n", "tag"], ascending=[True, False, True])
    top = counts.groupby("movieId").head(max_tags)
    return top.groupby("movieId")["tag"].agg(list).to_dict()
