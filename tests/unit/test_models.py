"""Testes dos componentes individuais: conteúdo, colaborativo e popularidade."""

import numpy as np
import pandas as pd
import pytest

from app.dataset import MovieLensData
from app.recommender.collaborative import CollaborativeModel
from app.recommender.content import ContentModel
from app.recommender.item_index import ItemIndex
from app.recommender.popularity import PopularityModel, minmax
from app.recommender.types import ItemRecord
from tests.conftest import KIDS, ROMANCE, SCIFI


@pytest.fixture
def index(movielens: MovieLensData) -> ItemIndex:
    return ItemIndex(movielens.movies["item_id"])


# ---------------------------------------------------------------- conteúdo
@pytest.fixture
def content(movielens: MovieLensData) -> ContentModel:
    return ContentModel().fit(movielens.item_records())


def test_content_vectors_are_normalized(content: ContentModel) -> None:
    norms = np.linalg.norm(content.matrix.toarray(), axis=1)
    # O filme sem gênero, tag ou ano não tem atributos: vetor nulo.
    assert np.allclose(norms[:12], 1.0)
    assert norms[12] == 0


def test_content_similarity_groups_genres(content: ContentModel, index: ItemIndex) -> None:
    sims = content.similarities(index.position(1))  # Toy Story
    best = [index.item_id(p) for p in np.argsort(-sims)[1:4]]
    assert set(best) <= set(KIDS)


def test_profile_from_favorite_genres(content: ContentModel, index: ItemIndex) -> None:
    profile = content.user_profile(np.array([], dtype=int), np.array([]), favorite_genres=["Romance"])
    assert profile is not None
    scores = content.scores(profile)
    romance = scores[index.positions(ROMANCE)]
    others = scores[index.positions(KIDS + SCIFI)]
    assert romance.min() > others.max()


def test_profile_without_signal_is_none(content: ContentModel) -> None:
    assert content.user_profile(np.array([], dtype=int), np.array([])) is None


def test_disliked_genres_lower_scores(content: ContentModel, index: ItemIndex) -> None:
    positions = index.positions([5])
    liked = content.user_profile(positions, np.array([1.0]))
    with_dislike = content.user_profile(positions, np.array([1.0]), disliked_genres=["Thriller"])
    pos = index.position(8)  # Blade Runner é Thriller
    assert content.scores(with_dislike)[pos] < content.scores(liked)[pos]


def test_content_add_item(content: ContentModel) -> None:
    before = content.matrix.shape[0]
    content.add_item(ItemRecord(item_id=99, title="Novo", genres=("Sci-Fi",), year=2024))
    assert content.matrix.shape[0] == before + 1
    assert content.matrix[before].nnz > 0


# ------------------------------------------------------------ colaborativo
@pytest.fixture
def cf(movielens: MovieLensData, index: ItemIndex) -> CollaborativeModel:
    return CollaborativeModel(n_components=3).fit(movielens.ratings, index)


def test_cf_fit_shapes(cf: CollaborativeModel, index: ItemIndex) -> None:
    assert cf.components is not None
    assert cf.components.shape == (3, len(index))


def test_cf_fold_in_for_new_user(cf: CollaborativeModel, index: ItemIndex) -> None:
    """Usuário que não existia no treino: avaliou bem dois filmes de ficção científica."""
    prediction = cf.predict(index.positions([5, 6]), np.array([5.0, 4.5]))
    assert prediction is not None
    deviation, mean = prediction
    assert 0.5 <= mean <= 5.0
    unseen_scifi = deviation[index.positions([7, 8])].mean()
    romance = deviation[index.positions(ROMANCE)].mean()
    assert unseen_scifi > romance


def test_cf_without_ratings_returns_none(cf: CollaborativeModel) -> None:
    assert cf.predict(np.array([], dtype=int), np.array([])) is None


def test_cf_add_item_is_cold(cf: CollaborativeModel) -> None:
    n = cf.components.shape[1]
    cf.add_item()
    assert cf.components.shape[1] == n + 1
    assert np.all(cf.components[:, -1] == 0)
    assert np.all(cf.similarities(n) == 0)


def test_cf_with_empty_ratings(index: ItemIndex) -> None:
    empty = pd.DataFrame(columns=["user_id", "item_id", "rating"])
    model = CollaborativeModel().fit(empty, index)
    assert not model.is_fitted


def test_user_mean_is_shrunk_towards_global(cf: CollaborativeModel) -> None:
    # Com uma só nota 5, a média encolhida fica abaixo de 5 e a nota gera sinal positivo.
    mean = cf.user_mean(np.array([5.0]))
    assert cf.global_mean < mean < 5.0


# ------------------------------------------------------------- popularidade
def test_minmax() -> None:
    assert list(minmax(np.array([2.0, 4.0, 3.0]))) == [0.0, 1.0, 0.5]
    assert list(minmax(np.array([1.0, 1.0]))) == [0.0, 0.0]


def test_popularity_prefers_well_rated_and_frequent(movielens: MovieLensData, index: ItemIndex) -> None:
    model = PopularityModel().fit(movielens.ratings, index)
    assert int(np.argmax(model.scores)) == index.position(9)  # Titanic: mais notas
    assert model.scores[index.position(13)] == 0  # sem nenhuma nota
    assert np.all((model.scores >= 0) & (model.scores <= 1))


def test_popularity_damps_single_perfect_rating(index: ItemIndex) -> None:
    """Uma única nota 5 não deve superar quatro notas 4,5."""
    ratings = pd.DataFrame(
        {
            "user_id": [1, 2, 3, 4, 5, 2, 3, 4, 5],
            "item_id": [1, 2, 2, 2, 2, 3, 3, 3, 3],
            "rating": [5.0, 4.5, 4.5, 4.5, 4.5, 3.0, 3.0, 2.0, 3.0],
        }
    )
    model = PopularityModel().fit(ratings, index)
    assert model.scores[index.position(2)] > model.scores[index.position(1)]
