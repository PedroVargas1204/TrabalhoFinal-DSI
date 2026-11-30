"""Modelos Pydantic de entrada e saída da API (aparecem no Swagger em /docs)."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.recommender import Strategy

GenreName = Annotated[str, Field(min_length=1, max_length=40, examples=["Comedy"])]
TagName = Annotated[str, Field(min_length=1, max_length=60)]
RatingValue = Annotated[
    float,
    Field(ge=0.5, le=5.0, multiple_of=0.5, description="Nota de 0,5 a 5,0 em passos de 0,5", examples=[4.5]),
]


# ----------------------------------------------------------------- avaliações
class RatingIn(BaseModel):
    item_id: int = Field(gt=0, examples=[1])
    rating: RatingValue


class RatingUpdate(BaseModel):
    rating: RatingValue


class RatingOut(BaseModel):
    item_id: int
    title: str
    rating: float
    rated_at: datetime


# ------------------------------------------------------------------- usuários
def _no_overlap(favorite: list[str] | None, disliked: list[str] | None) -> None:
    overlap = {g.lower() for g in favorite or []} & {g.lower() for g in disliked or []}
    if overlap:
        raise ValueError(f"Gêneros não podem ser favoritos e rejeitados ao mesmo tempo: {sorted(overlap)}")


def _unique_items(ratings: list[RatingIn] | None) -> None:
    ids = [r.item_id for r in ratings or []]
    if len(ids) != len(set(ids)):
        raise ValueError("Cada item pode aparecer apenas uma vez na lista de avaliações")


class UserCreate(BaseModel):
    name: str | None = Field(default=None, max_length=120, examples=["Ana"])
    favorite_genres: list[GenreName] = Field(
        default_factory=list, max_length=25, examples=[["Animation", "Comedy"]]
    )
    disliked_genres: list[GenreName] = Field(default_factory=list, max_length=25, examples=[["Horror"]])
    ratings: list[RatingIn] = Field(
        default_factory=list, max_length=500, description="Avaliações iniciais (opcional)"
    )

    @model_validator(mode="after")
    def _check(self) -> UserCreate:
        _no_overlap(self.favorite_genres, self.disliked_genres)
        _unique_items(self.ratings)
        return self


class PreferencesUpdate(BaseModel):
    """Campos omitidos (``null``) não são alterados. Avaliações são inseridas ou atualizadas."""

    favorite_genres: list[GenreName] | None = Field(
        default=None, max_length=25, examples=[["Sci-Fi", "Thriller"]]
    )
    disliked_genres: list[GenreName] | None = Field(default=None, max_length=25, examples=[["Romance"]])
    ratings: list[RatingIn] | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def _check(self) -> PreferencesUpdate:
        _no_overlap(self.favorite_genres, self.disliked_genres)
        _unique_items(self.ratings)
        return self


class UserOut(BaseModel):
    id: int
    name: str | None
    favorite_genres: list[str]
    disliked_genres: list[str]
    n_ratings: int
    created_at: datetime
    updated_at: datetime


# ---------------------------------------------------------------------- itens
class ItemCreate(BaseModel):
    title: str = Field(min_length=1, max_length=300, examples=["Duna: Parte Dois (2024)"])
    year: int | None = Field(default=None, ge=1870, le=2100, examples=[2024])
    genres: list[GenreName] = Field(default_factory=list, max_length=15, examples=[["Sci-Fi", "Adventure"]])
    tags: list[TagName] = Field(default_factory=list, max_length=50, examples=[["space", "desert"]])

    @field_validator("title")
    @classmethod
    def _strip_title(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("O título não pode ser vazio")
        return value


class ItemOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    year: int | None
    genres: list[str]
    tags: list[str]
    rating_count: int = 0
    rating_mean: float | None = None


class Page[T](BaseModel):
    total: int
    limit: int
    offset: int
    results: list[T]


# ------------------------------------------------------------ recomendações
class RecommendationOut(BaseModel):
    item: ItemOut
    score: float = Field(description="Pontuação final combinada, em [0, 1]")
    predicted_rating: float | None = Field(description="Nota prevista pela filtragem colaborativa")
    components: dict[str, float] = Field(description="Pontuação de cada componente, normalizada em [0, 1]")
    reason: str = Field(description="Explicação legível da recomendação")


class RecommendationsResponse(BaseModel):
    user_id: int
    strategy: Strategy
    genre: str | None
    n_ratings: int
    results: list[RecommendationOut]


class SimilarItemOut(BaseModel):
    item: ItemOut
    score: float


# ---------------------------------------------------------------------- modelo
class ModelInfoOut(BaseModel):
    trained_at: datetime | None
    training_seconds: float
    n_items: int
    n_users: int
    n_ratings: int
    latent_factors: int
    hyperparameters: dict[str, float]


class HealthOut(BaseModel):
    status: str
    model_trained: bool
    n_items: int
