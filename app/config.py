"""Configuração da aplicação via variáveis de ambiente (prefixo ``RECSYS_``).

Exemplo: ``RECSYS_DATABASE_URL=sqlite:////dados/app.db``. Também lê um arquivo
``.env`` na raiz do projeto, se existir.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

from app.recommender import EngineConfig


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RECSYS_", env_file=".env", extra="ignore")

    app_name: str = "Recomendador de Filmes"
    database_url: str = "sqlite:///./storage/recomendador.db"
    data_dir: str = "data/ml-latest-small"
    seed_on_startup: bool = True
    max_tags_per_item: int = 20

    # Hiperparâmetros do modelo (valores escolhidos com scripts/evaluate.py --tune)
    cf_components: int = 20
    hybrid_k: float = 10.0
    popularity_weight: float = 0.5
    preference_weight: float = 0.5
    mean_shrinkage: float = 3.0

    def engine_config(self) -> EngineConfig:
        return EngineConfig(
            cf_components=self.cf_components,
            hybrid_k=self.hybrid_k,
            popularity_weight=self.popularity_weight,
            preference_weight=self.preference_weight,
            mean_shrinkage=self.mean_shrinkage,
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
