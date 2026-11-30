"""Dependências injetadas nas rotas (sessão do banco e serviço de recomendação)."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.orm import Session

from app.database import session_scope
from app.recommender import RecommenderService


def get_db(request: Request) -> Iterator[Session]:
    yield from session_scope(request.app.state.session_factory)


def get_recommender(request: Request) -> RecommenderService:
    return request.app.state.recommender


DbSession = Annotated[Session, Depends(get_db)]
Recommender = Annotated[RecommenderService, Depends(get_recommender)]
