"""Rota de recomendações personalizadas."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Path, Query

from app import crud
from app.dependencies import DbSession, Recommender
from app.recommender import Strategy
from app.schemas import RecommendationOut, RecommendationsResponse

router = APIRouter(tags=["Recomendações"])


@router.get(
    "/users/{user_id}/recommendations",
    response_model=RecommendationsResponse,
    summary="Recomendações para um usuário",
)
def recommend(
    user_id: Annotated[int, Path(gt=0)],
    db: DbSession,
    recommender: Recommender,
    n: Annotated[int, Query(ge=1, le=100, description="Quantidade de itens")] = 10,
    strategy: Annotated[Strategy, Query(description="Estratégia de recomendação")] = Strategy.HYBRID,
    genre: Annotated[str | None, Query(description="Restringe a um gênero (ex.: Comedy)")] = None,
) -> RecommendationsResponse:
    """Retorna os `n` itens mais indicados que o usuário ainda não avaliou.

    **Estratégias**

    * `hybrid` (padrão): combina colaborativa e conteúdo com peso adaptativo — quanto
      mais notas o usuário tem, mais peso a colaborativa recebe — mais um pouco de popularidade.
    * `collaborative`: fatoração de matrizes (SVD) com *fold-in* do usuário.
    * `content`: similaridade de gêneros, tags e década com o perfil do usuário.
    * `popular`: mais populares e bem avaliados (não personalizado).

    Sem sinal suficiente para a estratégia pedida (ex.: usuário sem notas e sem gêneros
    favoritos), a resposta cai para `popular`. Cada item traz a pontuação de cada
    componente e uma explicação (`reason`).
    """
    user = crud.get_user(db, user_id)
    profile = crud.user_profile(db, user)
    if genre:
        genre = crud.canonical_genres(db, [genre])[0]
    recs = recommender.recommend(profile, n=n, strategy=strategy, genre=genre)
    items = crud.items_by_ids(db, [r.item_id for r in recs])
    return RecommendationsResponse(
        user_id=user_id,
        strategy=strategy,
        genre=genre,
        n_ratings=len(profile.ratings),
        results=[
            RecommendationOut(
                item=items[r.item_id],
                score=r.score,
                predicted_rating=r.predicted_rating,
                components=r.components,
                reason=r.reason,
            )
            for r in recs
            if r.item_id in items
        ],
    )
