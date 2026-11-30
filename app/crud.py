"""Acesso a dados: toda a interação com o banco fica aqui, fora das rotas.

As funções levantam exceções de domínio (``NotFoundError``, ``ConflictError``,
``InvalidGenreError``) que ``app.main`` converte em respostas HTTP.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from typing import Literal

import pandas as pd
from sqlalchemy import Select, delete, func, select
from sqlalchemy.orm import Session

from app.models import Item, Rating, User, join_list, split_list
from app.recommender import ItemRecord, UserProfile
from app.schemas import ItemCreate, ItemOut, PreferencesUpdate, RatingIn, RatingOut, UserCreate, UserOut


class NotFoundError(Exception):
    pass


class ConflictError(Exception):
    pass


class InvalidGenreError(ValueError):
    def __init__(self, invalid: Sequence[str], valid: Sequence[str]) -> None:
        self.invalid = list(invalid)
        self.valid = list(valid)
        super().__init__(f"Gêneros desconhecidos: {', '.join(self.invalid)}")


# ===================================================================== gêneros
def catalog_genres(db: Session) -> dict[str, str]:
    """Gêneros existentes no catálogo, indexados em minúsculas -> forma canônica."""
    genres: dict[str, str] = {}
    for raw in db.scalars(select(Item.genres).distinct()):
        for genre in split_list(raw):
            genres.setdefault(genre.lower(), genre)
    return dict(sorted(genres.items()))


def canonical_genres(db: Session, genres: Iterable[str]) -> list[str]:
    """Valida gêneros de preferência contra o catálogo e devolve a grafia oficial."""
    known = catalog_genres(db)
    result, invalid = [], []
    for genre in genres:
        canonical = known.get(genre.strip().lower())
        if canonical is None:
            invalid.append(genre)
        elif canonical not in result:
            result.append(canonical)
    if invalid:
        raise InvalidGenreError(invalid, list(known.values()))
    return result


# ==================================================================== usuários
def get_user(db: Session, user_id: int) -> User:
    user = db.get(User, user_id)
    if user is None:
        raise NotFoundError(f"Usuário {user_id} não encontrado")
    return user


def _rating_counts(db: Session, user_ids: Sequence[int]) -> dict[int, int]:
    if not user_ids:
        return {}
    rows = db.execute(
        select(Rating.user_id, func.count()).where(Rating.user_id.in_(user_ids)).group_by(Rating.user_id)
    )
    return dict(rows.all())


def to_user_out(user: User, n_ratings: int) -> UserOut:
    return UserOut(
        id=user.id,
        name=user.name,
        favorite_genres=user.favorite_genre_list,
        disliked_genres=user.disliked_genre_list,
        n_ratings=n_ratings,
        created_at=user.created_at,
        updated_at=user.updated_at,
    )


def user_out(db: Session, user: User) -> UserOut:
    return to_user_out(user, _rating_counts(db, [user.id]).get(user.id, 0))


def list_users(db: Session, limit: int, offset: int) -> tuple[int, list[UserOut]]:
    total = db.scalar(select(func.count()).select_from(User)) or 0
    users = list(db.scalars(select(User).order_by(User.id).limit(limit).offset(offset)))
    counts = _rating_counts(db, [u.id for u in users])
    return total, [to_user_out(u, counts.get(u.id, 0)) for u in users]


def create_user(db: Session, data: UserCreate) -> User:
    user = User(
        name=data.name,
        favorite_genres=join_list(canonical_genres(db, data.favorite_genres)),
        disliked_genres=join_list(canonical_genres(db, data.disliked_genres)),
    )
    db.add(user)
    db.flush()  # gera o id antes de inserir as notas
    if data.ratings:
        _upsert_ratings(db, user.id, data.ratings)
    db.commit()
    db.refresh(user)
    return user


def update_preferences(db: Session, user: User, data: PreferencesUpdate) -> User:
    if data.favorite_genres is not None:
        user.favorite_genres = join_list(canonical_genres(db, data.favorite_genres))
    if data.disliked_genres is not None:
        user.disliked_genres = join_list(canonical_genres(db, data.disliked_genres))
    # A checagem de sobreposição do schema só vê os campos enviados; aqui vemos o estado final.
    overlap = set(user.favorite_genre_list) & set(user.disliked_genre_list)
    if overlap:
        db.rollback()
        raise ConflictError(f"Gêneros não podem ser favoritos e rejeitados ao mesmo tempo: {sorted(overlap)}")
    if data.ratings:
        _upsert_ratings(db, user.id, data.ratings)
    user.updated_at = datetime.now(UTC)  # também quando só as notas mudaram
    db.commit()
    db.refresh(user)
    return user


# =================================================================== avaliações
def _upsert_ratings(db: Session, user_id: int, ratings: Sequence[RatingIn]) -> None:
    item_ids = [r.item_id for r in ratings]
    existing_items = set(db.scalars(select(Item.id).where(Item.id.in_(item_ids))))
    missing = sorted(set(item_ids) - existing_items)
    if missing:
        db.rollback()
        raise NotFoundError(f"Itens não encontrados: {missing}")
    current = {
        r.item_id: r
        for r in db.scalars(select(Rating).where(Rating.user_id == user_id, Rating.item_id.in_(item_ids)))
    }
    for entry in ratings:
        if entry.item_id in current:
            current[entry.item_id].rating = entry.rating
        else:
            db.add(Rating(user_id=user_id, item_id=entry.item_id, rating=entry.rating))


def set_rating(db: Session, user_id: int, item_id: int, rating: float) -> RatingOut:
    get_user(db, user_id)
    _upsert_ratings(db, user_id, [RatingIn(item_id=item_id, rating=rating)])
    db.commit()
    row = db.scalars(select(Rating).where(Rating.user_id == user_id, Rating.item_id == item_id)).one()
    return RatingOut(item_id=item_id, title=row.item.title, rating=row.rating, rated_at=row.rated_at)


def delete_rating(db: Session, user_id: int, item_id: int) -> None:
    get_user(db, user_id)
    result = db.execute(delete(Rating).where(Rating.user_id == user_id, Rating.item_id == item_id))
    if result.rowcount == 0:
        db.rollback()
        raise NotFoundError(f"O usuário {user_id} não avaliou o item {item_id}")
    db.commit()


def list_user_ratings(db: Session, user_id: int, limit: int, offset: int) -> tuple[int, list[RatingOut]]:
    get_user(db, user_id)
    total = db.scalar(select(func.count()).select_from(Rating).where(Rating.user_id == user_id)) or 0
    rows = db.execute(
        select(Rating.item_id, Item.title, Rating.rating, Rating.rated_at)
        .join(Item, Item.id == Rating.item_id)
        .where(Rating.user_id == user_id)
        .order_by(Rating.rating.desc(), Item.title)
        .limit(limit)
        .offset(offset)
    )
    return total, [RatingOut(item_id=r[0], title=r[1], rating=r[2], rated_at=r[3]) for r in rows]


def user_profile(db: Session, user: User) -> UserProfile:
    """Snapshot do usuário que o recomendador consome (lido do banco a cada consulta)."""
    rows = db.execute(select(Rating.item_id, Rating.rating).where(Rating.user_id == user.id))
    return UserProfile(
        ratings=dict(rows.all()),
        favorite_genres=tuple(user.favorite_genre_list),
        disliked_genres=tuple(user.disliked_genre_list),
    )


# ======================================================================== itens
def item_record(item: Item) -> ItemRecord:
    return ItemRecord(
        item_id=item.id,
        title=item.title,
        genres=tuple(item.genre_list),
        tags=tuple(item.tag_list),
        year=item.year,
    )


def get_item(db: Session, item_id: int) -> Item:
    item = db.get(Item, item_id)
    if item is None:
        raise NotFoundError(f"Item {item_id} não encontrado")
    return item


def create_item(db: Session, data: ItemCreate) -> Item:
    same_year = Item.year.is_(None) if data.year is None else Item.year == data.year
    duplicate = db.scalar(select(Item.id).where(func.lower(Item.title) == data.title.lower(), same_year))
    if duplicate is not None:
        raise ConflictError(f"Já existe um item com esse título e ano (id {duplicate})")
    item = Item(
        title=data.title,
        year=data.year,
        genres=join_list(_dedupe(g.strip() for g in data.genres)),
        tags=join_list(_dedupe(t.strip().lower() for t in data.tags)),
    )
    db.add(item)
    db.commit()
    db.refresh(item)
    return item


def _dedupe(values: Iterable[str]) -> list[str]:
    seen: dict[str, str] = {}
    for value in values:
        if value and value.lower() not in seen:
            seen[value.lower()] = value
    return list(seen.values())


def items_out(db: Session, items: Sequence[Item]) -> list[ItemOut]:
    """Converte itens para a saída da API, incluindo nº de notas e média."""
    ids = [i.id for i in items]
    stats: dict[int, tuple[int, float]] = {}
    if ids:
        rows = db.execute(
            select(Rating.item_id, func.count(), func.avg(Rating.rating))
            .where(Rating.item_id.in_(ids))
            .group_by(Rating.item_id)
        )
        stats = {item_id: (count, mean) for item_id, count, mean in rows}
    return [
        ItemOut(
            id=i.id,
            title=i.title,
            year=i.year,
            genres=i.genre_list,
            tags=i.tag_list,
            rating_count=stats.get(i.id, (0, None))[0],
            rating_mean=None if i.id not in stats else round(float(stats[i.id][1]), 2),
        )
        for i in items
    ]


def items_by_ids(db: Session, ids: Sequence[int]) -> dict[int, ItemOut]:
    items = list(db.scalars(select(Item).where(Item.id.in_(ids))))
    return {out.id: out for out in items_out(db, items)}


ItemSort = Literal["id", "title", "popularity"]


def list_items(
    db: Session,
    search: str | None,
    genre: str | None,
    sort: ItemSort,
    limit: int,
    offset: int,
) -> tuple[int, list[ItemOut]]:
    query: Select = select(Item)
    if search:
        query = query.where(Item.title.ilike(f"%{search.strip()}%"))
    if genre:
        # Gêneros ficam como "A|B|C"; as barras extras evitam casar "Drama" com "Docudrama".
        query = query.where(("|" + Item.genres + "|").ilike(f"%|{genre.strip()}|%"))
    total = db.scalar(select(func.count()).select_from(query.subquery())) or 0

    if sort == "popularity":
        stats = (
            select(Rating.item_id, func.count().label("n"), func.avg(Rating.rating).label("mean"))
            .group_by(Rating.item_id)
            .subquery()
        )
        query = query.outerjoin(stats, stats.c.item_id == Item.id).order_by(
            func.coalesce(stats.c.n, 0).desc(), func.coalesce(stats.c.mean, 0).desc(), Item.id
        )
    elif sort == "title":
        query = query.order_by(Item.title, Item.id)
    else:
        query = query.order_by(Item.id)
    items = list(db.scalars(query.limit(limit).offset(offset)))
    return total, items_out(db, items)


# ======================================================================= treino
def training_data(db: Session) -> tuple[list[ItemRecord], pd.DataFrame]:
    items = [item_record(i) for i in db.scalars(select(Item).order_by(Item.id))]
    rows = db.execute(select(Rating.user_id, Rating.item_id, Rating.rating)).all()
    ratings = pd.DataFrame(rows, columns=["user_id", "item_id", "rating"])
    return items, ratings
