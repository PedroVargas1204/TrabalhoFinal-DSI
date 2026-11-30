import pytest

from app.dataset import MovieLensData, parse_year, split_genres
from app.recommender.item_index import ItemIndex


@pytest.mark.parametrize(
    ("title", "year"),
    [
        ("Toy Story (1995)", 1995),
        ("Pride & Prejudice (2005) ", 2005),
        ("Ashes of Time (Dung che sai duk) (1994)", 1994),
        ("Untitled Experiment", None),
    ],
)
def test_parse_year(title: str, year: int | None) -> None:
    assert parse_year(title) == year


def test_split_genres_ignores_placeholder() -> None:
    assert split_genres("Action|Sci-Fi") == ["Action", "Sci-Fi"]
    assert split_genres("(no genres listed)") == []


def test_load_movielens_aggregates_tags(movielens: MovieLensData) -> None:
    movies = movielens.movies.set_index("item_id")
    assert len(movies) == 13
    # "pixar" aparece duas vezes no filme 1 (com grafias diferentes) e vira uma tag só.
    assert movies.loc[1, "tags"] == ["pixar"]
    assert movies.loc[2, "tags"] == ["ocean", "pixar"]
    assert movies.loc[13, "genres"] == []
    assert set(movielens.ratings.columns) == {"user_id", "item_id", "rating", "timestamp"}


def test_item_records(movielens: MovieLensData) -> None:
    records = {r.item_id: r for r in movielens.item_records()}
    assert records[5].year == 1999
    assert records[13].year is None
    assert "Sci-Fi" in records[5].genres


def test_item_index_roundtrip() -> None:
    index = ItemIndex([10, 20])
    assert index.append(30) == 2
    assert list(index.positions([30, 10])) == [2, 0]
    assert index.item_id(1) == 20
    assert 20 in index and 99 not in index
    with pytest.raises(ValueError):
        index.append(10)
