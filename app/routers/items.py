"""Rotas do catálogo de itens (filmes)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Path, Query, status

from app import crud
from app.dependencies import DbSession, Recommender
from app.schemas import ItemCreate, ItemOut, Page, SimilarItemOut

router = APIRouter(tags=["Itens"])

ItemId = Annotated[int, Path(gt=0, description="ID do item")]


@router.post("/items", response_model=ItemOut, status_code=status.HTTP_201_CREATED, summary="Cadastrar item")
def create_item(data: ItemCreate, db: DbSession, recommender: Recommender) -> ItemOut:
    """Adiciona um item ao catálogo.

    O item entra no modelo na hora: já pode ser recomendado **por conteúdo**
    (gêneros, tags, década). A parte colaborativa passa a considerá-lo depois de
    receber notas e de um re-treino (`POST /model/retrain`).
    """
    item = crud.create_item(db, data)
    recommender.add_item(crud.item_record(item))
    return crud.items_out(db, [item])[0]


@router.get("/items", response_model=Page[ItemOut], summary="Listar e buscar itens")
def list_items(
    db: DbSession,
    search: Annotated[str | None, Query(max_length=100, description="Trecho do título")] = None,
    genre: Annotated[str | None, Query(max_length=40, description="Filtra por gênero")] = None,
    sort: Annotated[crud.ItemSort, Query(description="Ordenação")] = "id",
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Page[ItemOut]:
    total, items = crud.list_items(db, search, genre, sort, limit, offset)
    return Page(total=total, limit=limit, offset=offset, results=items)


@router.get("/items/{item_id}", response_model=ItemOut, summary="Consultar item")
def get_item(item_id: ItemId, db: DbSession) -> ItemOut:
    return crud.items_out(db, [crud.get_item(db, item_id)])[0]


@router.get("/items/{item_id}/similar", response_model=list[SimilarItemOut], summary="Itens parecidos")
def similar_items(
    item_id: ItemId,
    db: DbSession,
    recommender: Recommender,
    n: Annotated[int, Query(ge=1, le=50)] = 10,
) -> list[SimilarItemOut]:
    """Itens mais parecidos, combinando conteúdo e fatores latentes da filtragem colaborativa
    ("quem gostou deste também gostou de...")."""
    crud.get_item(db, item_id)
    if not recommender.knows_item(item_id):
        raise crud.ConflictError("Item ainda não está no modelo; execute POST /model/retrain")
    similar = recommender.similar_items(item_id, n=n)
    items = crud.items_by_ids(db, [s.item_id for s in similar])
    return [SimilarItemOut(item=items[s.item_id], score=s.score) for s in similar if s.item_id in items]


@router.get("/genres", response_model=list[str], summary="Listar gêneros do catálogo")
def list_genres(db: DbSession) -> list[str]:
    return list(crud.catalog_genres(db).values())
