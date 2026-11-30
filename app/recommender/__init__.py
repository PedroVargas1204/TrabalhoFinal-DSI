"""Modelo de recomendação híbrido (colaborativo + conteúdo + popularidade)."""

from app.recommender.engine import EngineConfig, RecommenderEngine
from app.recommender.service import ModelInfo, RecommenderService
from app.recommender.types import (
    ItemRecord,
    Recommendation,
    SimilarItem,
    Strategy,
    UserProfile,
)

__all__ = [
    "EngineConfig",
    "ItemRecord",
    "ModelInfo",
    "Recommendation",
    "RecommenderEngine",
    "RecommenderService",
    "SimilarItem",
    "Strategy",
    "UserProfile",
]
