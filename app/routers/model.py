"""Rotas de gerenciamento do modelo."""

from __future__ import annotations

from dataclasses import asdict

from fastapi import APIRouter
from sqlalchemy.orm import Session

from app import crud
from app.dependencies import DbSession, Recommender
from app.recommender import ModelInfo, RecommenderService
from app.schemas import ModelInfoOut

router = APIRouter(prefix="/model", tags=["Modelo"])


def to_model_info_out(info: ModelInfo) -> ModelInfoOut:
    return ModelInfoOut(
        trained_at=info.trained_at,
        training_seconds=info.training_seconds,
        n_items=info.n_items,
        n_users=info.n_users,
        n_ratings=info.n_ratings,
        latent_factors=info.latent_factors,
        hyperparameters={k: float(v) for k, v in asdict(info.config).items()},
    )


def retrain(db: Session, recommender: RecommenderService) -> ModelInfo:
    """Carrega itens e notas do banco e treina o modelo (usado também na inicialização)."""
    items, ratings = crud.training_data(db)
    return recommender.fit(items, ratings)


@router.get("", response_model=ModelInfoOut, summary="Informações do modelo")
def model_info(recommender: Recommender) -> ModelInfoOut:
    return to_model_info_out(recommender.info())


@router.post("/retrain", response_model=ModelInfoOut, summary="Re-treinar o modelo")
def retrain_model(db: DbSession, recommender: Recommender) -> ModelInfoOut:
    """Re-treina todos os componentes com os dados atuais do banco.

    Não é necessário para notas novas (elas já entram na hora via *fold-in*), mas
    atualiza os fatores latentes dos itens e a popularidade — útil depois de muitas
    notas novas ou de cadastrar itens.
    """
    return to_model_info_out(retrain(db, recommender))
