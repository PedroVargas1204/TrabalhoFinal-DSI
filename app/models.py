"""Tabelas do banco de dados (ORM SQLAlchemy 2.0)."""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import TypeDecorator

from app.database import Base

LIST_SEPARATOR = "|"  # mesmo separador usado pelo MovieLens


def _now() -> datetime:
    return datetime.now(UTC)


class UTCDateTime(TypeDecorator[datetime]):
    """Grava em UTC e devolve datas com fuso (o SQLite descarta o fuso ao armazenar)."""

    impl = DateTime
    cache_ok = True

    def process_bind_param(self, value: datetime | None, dialect: object) -> datetime | None:
        if value is not None and value.tzinfo is not None:
            value = value.astimezone(UTC).replace(tzinfo=None)
        return value

    def process_result_value(self, value: datetime | None, dialect: object) -> datetime | None:
        return value.replace(tzinfo=UTC) if value is not None and value.tzinfo is None else value


def join_list(values: list[str] | tuple[str, ...]) -> str:
    return LIST_SEPARATOR.join(values)


def split_list(value: str | None) -> list[str]:
    return [v for v in (value or "").split(LIST_SEPARATOR) if v]


class Item(Base):
    __tablename__ = "items"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    title: Mapped[str] = mapped_column(String(300), index=True)
    year: Mapped[int | None] = mapped_column(Integer, nullable=True)
    genres: Mapped[str] = mapped_column(String(500), default="")
    tags: Mapped[str] = mapped_column(String(2000), default="")
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=_now)

    ratings: Mapped[list[Rating]] = relationship(back_populates="item", cascade="all, delete-orphan")

    @property
    def genre_list(self) -> list[str]:
        return split_list(self.genres)

    @property
    def tag_list(self) -> list[str]:
        return split_list(self.tags)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str | None] = mapped_column(String(120), nullable=True)
    favorite_genres: Mapped[str] = mapped_column(String(500), default="")
    disliked_genres: Mapped[str] = mapped_column(String(500), default="")
    created_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=_now)
    updated_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=_now, onupdate=_now)

    ratings: Mapped[list[Rating]] = relationship(back_populates="user", cascade="all, delete-orphan")

    @property
    def favorite_genre_list(self) -> list[str]:
        return split_list(self.favorite_genres)

    @property
    def disliked_genre_list(self) -> list[str]:
        return split_list(self.disliked_genres)


class Rating(Base):
    __tablename__ = "ratings"
    __table_args__ = (
        UniqueConstraint("user_id", "item_id", name="uq_rating_user_item"),
        CheckConstraint("rating >= 0.5 AND rating <= 5.0", name="ck_rating_range"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id", ondelete="CASCADE"), index=True)
    rating: Mapped[float] = mapped_column(Float)
    rated_at: Mapped[datetime] = mapped_column(UTCDateTime(), default=_now, onupdate=_now)

    user: Mapped[User] = relationship(back_populates="ratings")
    item: Mapped[Item] = relationship(back_populates="ratings")
