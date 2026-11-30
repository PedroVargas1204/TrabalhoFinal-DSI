"""Rotas de usuários, preferências e avaliações."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Path, Query, Response, status

from app import crud
from app.dependencies import DbSession
from app.schemas import Page, PreferencesUpdate, RatingOut, RatingUpdate, UserCreate, UserOut

router = APIRouter(prefix="/users", tags=["Usuários"])

UserId = Annotated[int, Path(gt=0, description="ID do usuário")]
ItemId = Annotated[int, Path(gt=0, description="ID do item")]
Limit = Annotated[int, Query(ge=1, le=100)]
Offset = Annotated[int, Query(ge=0)]


@router.post("", response_model=UserOut, status_code=status.HTTP_201_CREATED, summary="Cadastrar usuário")
def create_user(data: UserCreate, db: DbSession) -> UserOut:
    """Cria um usuário. Gêneros favoritos/rejeitados e avaliações iniciais são opcionais,
    mas ajudam o sistema a recomendar bem desde a primeira consulta (*cold start*)."""
    user = crud.create_user(db, data)
    return crud.user_out(db, user)


@router.get("", response_model=Page[UserOut], summary="Listar usuários")
def list_users(db: DbSession, limit: Limit = 20, offset: Offset = 0) -> Page[UserOut]:
    total, users = crud.list_users(db, limit, offset)
    return Page(total=total, limit=limit, offset=offset, results=users)


@router.get("/{user_id}", response_model=UserOut, summary="Consultar usuário")
def get_user(user_id: UserId, db: DbSession) -> UserOut:
    return crud.user_out(db, crud.get_user(db, user_id))


@router.put("/{user_id}/preferences", response_model=UserOut, summary="Atualizar preferências")
def update_preferences(user_id: UserId, data: PreferencesUpdate, db: DbSession) -> UserOut:
    """Atualiza gêneros favoritos, gêneros rejeitados e/ou avaliações.

    * Campos omitidos não são alterados; envie `[]` para limpar uma lista de gêneros.
    * Avaliações são inseridas ou sobrescritas (*upsert*).
    * Gêneros rejeitados são **excluídos** das recomendações.
    * As mudanças valem na próxima recomendação, sem precisar re-treinar o modelo.
    """
    user = crud.update_preferences(db, crud.get_user(db, user_id), data)
    return crud.user_out(db, user)


@router.get("/{user_id}/ratings", response_model=Page[RatingOut], summary="Listar avaliações do usuário")
def list_ratings(user_id: UserId, db: DbSession, limit: Limit = 50, offset: Offset = 0) -> Page[RatingOut]:
    total, ratings = crud.list_user_ratings(db, user_id, limit, offset)
    return Page(total=total, limit=limit, offset=offset, results=ratings)


@router.put("/{user_id}/ratings/{item_id}", response_model=RatingOut, summary="Avaliar item")
def rate_item(user_id: UserId, item_id: ItemId, data: RatingUpdate, db: DbSession) -> RatingOut:
    """Cria ou atualiza a nota do usuário para um item."""
    return crud.set_rating(db, user_id, item_id, data.rating)


@router.delete(
    "/{user_id}/ratings/{item_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Remover avaliação"
)
def delete_rating(user_id: UserId, item_id: ItemId, db: DbSession) -> Response:
    crud.delete_rating(db, user_id, item_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
