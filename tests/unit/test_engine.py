"""Testes do motor híbrido (combinação, filtros, fallback e explicações)."""

from dataclasses import replace

import pandas as pd

from app.recommender import (
    EngineConfig,
    ItemRecord,
    RecommenderEngine,
    RecommenderService,
    Strategy,
    UserProfile,
)
from tests.conftest import KIDS, ROMANCE, SCIFI, TEST_ENGINE_CONFIG


def ids(recs) -> list[int]:
    return [r.item_id for r in recs]


def test_new_user_without_signal_gets_popular_items(engine: RecommenderEngine) -> None:
    recs = engine.recommend(UserProfile(), n=3)
    assert ids(recs)[0] == 9  # Titanic é o mais popular
    assert all(r.reason == "Popular e bem avaliado entre os usuários" for r in recs)
    assert all(set(r.components) == {"popularity"} for r in recs)


def test_rated_items_are_excluded(engine: RecommenderEngine) -> None:
    user = UserProfile(ratings={1: 5.0, 2: 5.0, 9: 1.0})
    assert not set(ids(engine.recommend(user, n=10))) & {1, 2, 9}


def test_kids_fan_gets_animation(engine: RecommenderEngine) -> None:
    recs = engine.recommend(UserProfile(ratings={1: 5.0, 2: 5.0}), n=2)
    assert set(ids(recs)) == {3, 4}
    assert recs[0].reason.startswith("Porque você gostou de")
    assert recs[0].predicted_rating is not None and 0.5 <= recs[0].predicted_rating <= 5.0


def test_favorite_genres_drive_cold_start(engine: RecommenderEngine) -> None:
    recs = engine.recommend(UserProfile(favorite_genres=("Sci-Fi",)), n=4)
    assert set(ids(recs)) == set(SCIFI)
    assert "gêneros favoritos" in recs[0].reason


def test_genre_filter(engine: RecommenderEngine) -> None:
    recs = engine.recommend(UserProfile(ratings={1: 5.0}), n=10, genre="romance")
    assert recs and set(ids(recs)) <= set(ROMANCE)


def test_disliked_genres_are_excluded(engine: RecommenderEngine) -> None:
    recs = engine.recommend(UserProfile(disliked_genres=("Drama",)), n=20)
    assert not set(ids(recs)) & set(ROMANCE)


def test_strategies_use_only_their_components(engine: RecommenderEngine) -> None:
    user = UserProfile(ratings={5: 5.0, 6: 4.5})
    collaborative = engine.recommend(user, n=3, strategy=Strategy.COLLABORATIVE)
    content = engine.recommend(user, n=3, strategy=Strategy.CONTENT)
    assert all(r.score == r.components["collaborative"] for r in collaborative)
    assert all(r.score == r.components["content"] for r in content)
    assert content[0].predicted_rating is None


def test_collaborative_without_ratings_falls_back_to_popularity(engine: RecommenderEngine) -> None:
    recs = engine.recommend(UserProfile(), n=1, strategy=Strategy.COLLABORATIVE)
    assert ids(recs) == [9]


def test_adaptive_weights() -> None:
    engine = RecommenderEngine(EngineConfig(hybrid_k=10, popularity_weight=0.2))
    few = engine._weights(2, has_cf=True, has_content=True, strategy=Strategy.HYBRID)
    many = engine._weights(200, has_cf=True, has_content=True, strategy=Strategy.HYBRID)
    assert few["content"] > few["collaborative"]
    assert many["collaborative"] > many["content"]
    assert abs(sum(many.values()) - 1.0) < 1e-9
    assert engine._weights(5, has_cf=False, has_content=False, strategy=Strategy.HYBRID) == {
        "popularity": 1.0
    }


def test_new_item_is_recommendable_by_content(engine: RecommenderEngine) -> None:
    engine.add_item(
        ItemRecord(item_id=100, title="Novo Sci-Fi (2024)", genres=("Sci-Fi", "Thriller"), year=2024)
    )
    recs = engine.recommend(UserProfile(favorite_genres=("Thriller",)), n=3, strategy=Strategy.CONTENT)
    assert 100 in ids(recs)


def test_similar_items(engine: RecommenderEngine) -> None:
    similar = engine.similar_items(5, n=3)
    assert 5 not in ids(similar)
    assert set(ids(similar)) <= set(SCIFI)


def test_ratings_for_unknown_items_are_ignored(engine: RecommenderEngine) -> None:
    assert engine.recommend(UserProfile(ratings={9999: 5.0}), n=1)


def test_empty_engine() -> None:
    engine = RecommenderEngine().fit([], pd.DataFrame(columns=["user_id", "item_id", "rating"]))
    assert engine.recommend(UserProfile(), n=5) == []


def test_catalog_without_ratings_still_recommends_by_content() -> None:
    items = [
        ItemRecord(1, "A", ("Comedy",)),
        ItemRecord(2, "B", ("Horror",)),
        ItemRecord(3, "C", ("Comedy", "Romance")),
    ]
    engine = RecommenderEngine().fit(items, pd.DataFrame(columns=["user_id", "item_id", "rating"]))
    recs = engine.recommend(UserProfile(favorite_genres=("Comedy",)), n=2)
    assert set(ids(recs)) == {1, 3}


def test_service_retrain_and_info(movielens) -> None:
    service = RecommenderService(replace(TEST_ENGINE_CONFIG))
    assert service.info().trained_at is None
    info = service.fit(movielens.item_records(), movielens.ratings)
    assert info.n_items == 13 and info.n_users == 8 and info.latent_factors == 3
    assert service.knows_item(1)
    assert service.recommend(UserProfile(ratings={1: 5.0}), n=1)
    service.add_item(ItemRecord(item_id=50, title="X", genres=("Comedy",)))
    assert service.knows_item(50)
    assert service.info().n_items == 14
    assert {r.item_id for r in service.recommend(UserProfile(), n=20)} >= set(KIDS)
