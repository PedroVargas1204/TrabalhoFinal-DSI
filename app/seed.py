"""Popula o banco com o MovieLens na primeira execução.

Pode ser chamado manualmente:  ``python -m app.seed [--force]``
"""

from __future__ import annotations

import argparse
import logging
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from sqlalchemy import Engine, delete, func, insert, select
from sqlalchemy.orm import Session

from app.database import Base
from app.dataset import load_movielens
from app.models import Item, Rating, User, join_list

logger = logging.getLogger(__name__)
BATCH = 20_000


def database_is_empty(session: Session) -> bool:
    return (session.scalar(select(func.count()).select_from(Item)) or 0) == 0


def seed_from_movielens(engine: Engine, data_dir: str | Path, max_tags_per_item: int = 20) -> dict[str, int]:
    """Insere filmes, usuários e notas. Retorna a contagem do que foi inserido."""
    data = load_movielens(data_dir, max_tags_per_item=max_tags_per_item)
    now = datetime.now(UTC)

    items = [
        {
            "id": int(row.item_id),
            "title": row.title,
            "year": None if pd.isna(row.year) else int(row.year),
            "genres": join_list(row.genres),
            "tags": join_list(row.tags),
            "created_at": now,
        }
        for row in data.movies.itertuples(index=False)
    ]
    user_ids = sorted(int(u) for u in data.ratings["user_id"].unique())
    users = [
        {
            "id": u,
            "name": None,
            "favorite_genres": "",
            "disliked_genres": "",
            "created_at": now,
            "updated_at": now,
        }
        for u in user_ids
    ]
    known_items = {i["id"] for i in items}
    ratings_df = data.ratings[data.ratings["item_id"].isin(known_items)]
    ratings = [
        {
            "user_id": int(r.user_id),
            "item_id": int(r.item_id),
            "rating": float(r.rating),
            "rated_at": datetime.fromtimestamp(int(r.timestamp), tz=UTC),
        }
        for r in ratings_df.itertuples(index=False)
    ]

    with engine.begin() as conn:
        for table, rows in ((Item, items), (User, users), (Rating, ratings)):
            for start in range(0, len(rows), BATCH):
                conn.execute(insert(table), rows[start : start + BATCH])

    counts = {"items": len(items), "users": len(users), "ratings": len(ratings)}
    logger.info("Banco populado com MovieLens: %s", counts)
    return counts


def main() -> None:
    from app.config import get_settings
    from app.database import make_engine

    parser = argparse.ArgumentParser(description="Popula o banco com o MovieLens")
    parser.add_argument("--force", action="store_true", help="apaga os dados atuais antes de popular")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    settings = get_settings()
    engine = make_engine(settings.database_url)
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        if not database_is_empty(session):
            if not args.force:
                print("O banco já tem dados. Use --force para recriar.")
                return
            for table in (Rating, User, Item):
                session.execute(delete(table))
            session.commit()
    print(seed_from_movielens(engine, settings.data_dir, settings.max_tags_per_item))


if __name__ == "__main__":
    main()
