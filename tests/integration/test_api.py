"""Testes de integração: sobem a API inteira com um SQLite temporário e o mini-MovieLens."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from tests.conftest import KIDS, ROMANCE, SCIFI

pytestmark = pytest.mark.integration


def new_user(client: TestClient, **payload) -> dict:
    response = client.post("/users", json=payload)
    assert response.status_code == 201, response.text
    return response.json()


def rec_ids(client: TestClient, user_id: int, **params) -> list[int]:
    response = client.get(f"/users/{user_id}/recommendations", params=params)
    assert response.status_code == 200, response.text
    return [r["item"]["id"] for r in response.json()["results"]]


# ====================================================================== sistema
def test_health_and_docs(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok", "model_trained": True, "n_items": 13}
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert "/users/{user_id}/recommendations" in schema["paths"]


def test_genres(client: TestClient) -> None:
    genres = client.get("/genres").json()
    assert "Sci-Fi" in genres and "(no genres listed)" not in genres


def test_seed_runs_only_once(settings: Settings) -> None:
    with TestClient(create_app(settings)) as first:
        first.post("/users", json={"name": "persistente"})
    with TestClient(create_app(settings)) as second:
        assert second.get("/users").json()["total"] == 9  # 8 do MovieLens + 1 criado
        assert second.get("/model").json()["n_ratings"] == 49


# ===================================================================== usuários
def test_create_user_canonicalizes_genres(client: TestClient) -> None:
    user = new_user(client, name="Ana", favorite_genres=["sci-fi", "SCI-FI", "thriller"])
    assert user["favorite_genres"] == ["Sci-Fi", "Thriller"]
    assert user["n_ratings"] == 0
    assert client.get(f"/users/{user['id']}").json()["name"] == "Ana"


def test_create_user_with_initial_ratings(client: TestClient) -> None:
    user = new_user(client, ratings=[{"item_id": 1, "rating": 5}, {"item_id": 2, "rating": 4.5}])
    assert user["n_ratings"] == 2


@pytest.mark.parametrize(
    ("payload", "status"),
    [
        ({"favorite_genres": ["Banana"]}, 422),
        ({"favorite_genres": ["Drama"], "disliked_genres": ["drama"]}, 422),
        ({"ratings": [{"item_id": 1, "rating": 6}]}, 422),
        ({"ratings": [{"item_id": 1, "rating": 4.2}]}, 422),
        ({"ratings": [{"item_id": 1, "rating": 4}, {"item_id": 1, "rating": 3}]}, 422),
        ({"ratings": [{"item_id": 999, "rating": 4}]}, 404),
    ],
)
def test_create_user_validation(client: TestClient, payload: dict, status: int) -> None:
    assert client.post("/users", json=payload).status_code == status
    assert client.get("/users").json()["total"] == 8  # nada foi gravado


def test_invalid_genre_lists_valid_options(client: TestClient) -> None:
    body = client.post("/users", json={"favorite_genres": ["Banana"]}).json()
    assert "Comedy" in body["valid_genres"]


def test_list_users_pagination(client: TestClient) -> None:
    page = client.get("/users", params={"limit": 3, "offset": 6}).json()
    assert page["total"] == 8 and [u["id"] for u in page["results"]] == [7, 8]
    assert page["results"][0]["n_ratings"] > 0


def test_unknown_user(client: TestClient) -> None:
    assert client.get("/users/999").status_code == 404
    assert client.get("/users/999/recommendations").status_code == 404


# ================================================================ preferências
def test_update_preferences(client: TestClient) -> None:
    user = new_user(client, favorite_genres=["Comedy"], disliked_genres=["Horror"])
    response = client.put(
        f"/users/{user['id']}/preferences",
        json={"favorite_genres": ["Sci-Fi"], "ratings": [{"item_id": 5, "rating": 5}]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["favorite_genres"] == ["Sci-Fi"]
    assert body["disliked_genres"] == ["Horror"]  # campo omitido não muda
    assert body["n_ratings"] == 1

    cleared = client.put(f"/users/{user['id']}/preferences", json={"disliked_genres": []}).json()
    assert cleared["disliked_genres"] == []


def test_preferences_conflict_with_existing_dislike(client: TestClient) -> None:
    user = new_user(client, disliked_genres=["Romance"])
    response = client.put(f"/users/{user['id']}/preferences", json={"favorite_genres": ["Romance"]})
    assert response.status_code == 409
    assert client.get(f"/users/{user['id']}").json()["favorite_genres"] == []


# =================================================================== avaliações
def test_rating_lifecycle(client: TestClient) -> None:
    uid = new_user(client)["id"]
    created = client.put(f"/users/{uid}/ratings/5", json={"rating": 4})
    assert created.status_code == 200 and created.json()["title"] == "Matrix, The (1999)"
    updated = client.put(f"/users/{uid}/ratings/5", json={"rating": 2.5}).json()
    assert updated["rating"] == 2.5

    ratings = client.get(f"/users/{uid}/ratings").json()
    assert ratings["total"] == 1 and ratings["results"][0]["rating"] == 2.5

    assert client.delete(f"/users/{uid}/ratings/5").status_code == 204
    assert client.delete(f"/users/{uid}/ratings/5").status_code == 404
    assert client.get(f"/users/{uid}/ratings").json()["total"] == 0


def test_rating_errors(client: TestClient) -> None:
    uid = new_user(client)["id"]
    assert client.put(f"/users/{uid}/ratings/999", json={"rating": 4}).status_code == 404
    assert client.put("/users/999/ratings/1", json={"rating": 4}).status_code == 404
    assert client.put(f"/users/{uid}/ratings/1", json={"rating": 0}).status_code == 422


# ======================================================================== itens
def test_list_and_search_items(client: TestClient) -> None:
    page = client.get("/items", params={"genre": "sci-fi"}).json()
    assert page["total"] == 4 and {i["id"] for i in page["results"]} == set(SCIFI)

    found = client.get("/items", params={"search": "matrix"}).json()["results"]
    assert [i["id"] for i in found] == [5]

    popular = client.get("/items", params={"sort": "popularity", "limit": 1}).json()["results"][0]
    assert popular["id"] == 9 and popular["rating_count"] == 5 and popular["rating_mean"] == 4.5


def test_genre_filter_does_not_match_substrings(client: TestClient) -> None:
    client.post("/items", json={"title": "Docu", "genres": ["Docudrama"]})
    titles = [
        i["title"] for i in client.get("/items", params={"genre": "Drama", "limit": 100}).json()["results"]
    ]
    assert "Docu" not in titles


def test_get_item(client: TestClient) -> None:
    item = client.get("/items/1").json()
    assert item["title"] == "Toy Story (1995)" and item["year"] == 1995 and item["tags"] == ["pixar"]
    assert client.get("/items/999").status_code == 404


def test_create_item(client: TestClient) -> None:
    payload = {
        "title": "Duna: Parte Dois (2024)",
        "year": 2024,
        "genres": ["Sci-Fi", "Adventure"],
        "tags": ["Space"],
    }
    response = client.post("/items", json=payload)
    assert response.status_code == 201
    item = response.json()
    assert item["tags"] == ["space"] and item["rating_count"] == 0
    assert client.post("/items", json={**payload, "title": "duna: parte dois (2024)"}).status_code == 409
    assert client.post("/items", json={"title": "   "}).status_code == 422


def test_similar_items(client: TestClient) -> None:
    similar = client.get("/items/1/similar", params={"n": 3}).json()
    assert {s["item"]["id"] for s in similar} <= set(KIDS)
    assert all(s["item"]["id"] != 1 for s in similar)


def test_new_item_is_immediately_in_the_model(client: TestClient) -> None:
    new_id = client.post("/items", json={"title": "Romance Novo", "genres": ["Romance", "Drama"]}).json()[
        "id"
    ]
    similar = client.get(f"/items/{new_id}/similar", params={"n": 4}).json()
    assert {s["item"]["id"] for s in similar} == set(ROMANCE)

    uid = new_user(client, favorite_genres=["Romance"])["id"]
    assert new_id in rec_ids(client, uid, strategy="content", n=5)


# =============================================================== recomendações
def test_cold_start_user_gets_popular_items(client: TestClient) -> None:
    uid = new_user(client)["id"]
    body = client.get(f"/users/{uid}/recommendations", params={"n": 3}).json()
    assert body["n_ratings"] == 0 and body["strategy"] == "hybrid"
    assert body["results"][0]["item"]["id"] == 9
    assert body["results"][0]["reason"] == "Popular e bem avaliado entre os usuários"


def test_favorite_genres_personalize_cold_start(client: TestClient) -> None:
    uid = new_user(client, favorite_genres=["Sci-Fi"])["id"]
    assert set(rec_ids(client, uid, n=4)) == set(SCIFI)


def test_recommendations_react_to_new_ratings_without_retrain(client: TestClient) -> None:
    uid = new_user(client)["id"]
    before = rec_ids(client, uid, n=3)
    client.put(
        f"/users/{uid}/preferences",
        json={"ratings": [{"item_id": 1, "rating": 5}, {"item_id": 2, "rating": 5}]},
    )
    after = client.get(f"/users/{uid}/recommendations", params={"n": 2}).json()
    after_ids = [r["item"]["id"] for r in after["results"]]
    assert after_ids != before
    assert set(after_ids) == {3, 4}  # os outros filmes de animação
    assert not {1, 2} & set(after_ids)
    first = after["results"][0]
    assert set(first["components"]) == {"collaborative", "content", "popularity"}
    assert first["predicted_rating"] is not None
    assert first["reason"].startswith("Porque você gostou de")


def test_recommendation_filters(client: TestClient) -> None:
    uid = new_user(client, disliked_genres=["Animation"], ratings=[{"item_id": 5, "rating": 5}])["id"]
    assert not set(rec_ids(client, uid, n=20)) & set(KIDS)

    body = client.get(f"/users/{uid}/recommendations", params={"genre": "romance"}).json()
    assert body["genre"] == "Romance"
    assert {r["item"]["id"] for r in body["results"]} <= set(ROMANCE)


@pytest.mark.parametrize("strategy", ["hybrid", "collaborative", "content", "popular"])
def test_all_strategies(client: TestClient, strategy: str) -> None:
    ids = rec_ids(client, 4, strategy=strategy, n=5)
    assert ids and not set(ids) & set(SCIFI)  # usuário 4 já avaliou todos os de sci-fi


def test_recommendation_param_validation(client: TestClient) -> None:
    assert client.get("/users/1/recommendations", params={"strategy": "magic"}).status_code == 422
    assert client.get("/users/1/recommendations", params={"n": 0}).status_code == 422
    assert client.get("/users/1/recommendations", params={"genre": "Banana"}).status_code == 422


# ======================================================================= modelo
def test_model_info_and_retrain(client: TestClient) -> None:
    info = client.get("/model").json()
    assert info["n_items"] == 13 and info["n_users"] == 8 and info["n_ratings"] == 49
    assert info["hyperparameters"]["cf_components"] == 3

    uid = new_user(client)["id"]
    client.put(f"/users/{uid}/ratings/1", json={"rating": 5})
    retrained = client.post("/model/retrain").json()
    assert retrained["n_ratings"] == 50 and retrained["n_users"] == 9
    assert retrained["trained_at"] >= info["trained_at"]
