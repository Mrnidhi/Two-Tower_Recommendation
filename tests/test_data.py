"""Tests for data loading and preprocessing."""

import pytest
import numpy as np
import pandas as pd

from src.data.movielens import (
    MovieLensLoader, create_user_features, create_movie_features,
    get_user_positive_items, sample_negative_items,
)


class TestMovieLensLoader:

    @pytest.fixture
    def mock_data_path(self, tmp_path):
        (tmp_path / "ratings.dat").write_text(
            "1::1::5::978300760\n1::2::3::978300760\n2::1::4::978300760\n2::3::5::978300760\n"
        )
        (tmp_path / "users.dat").write_text("1::F::25::10::12345\n2::M::35::7::67890\n")
        (tmp_path / "movies.dat").write_text(
            "1::Toy Story (1995)::Animation|Children's|Comedy\n"
            "2::Jumanji (1995)::Action|Adventure\n"
            "3::Heat (1995)::Action|Crime|Thriller\n"
        )
        return tmp_path

    def test_validate_data_path_success(self, mock_data_path):
        assert MovieLensLoader(str(mock_data_path)) is not None

    def test_validate_data_path_failure(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            MovieLensLoader(str(tmp_path))

    def test_load_ratings(self, mock_data_path):
        ratings = MovieLensLoader(str(mock_data_path)).load_ratings()
        assert len(ratings) == 4
        assert {"user_id", "movie_id", "rating", "datetime"} <= set(ratings.columns)

    def test_load_users(self, mock_data_path):
        users = MovieLensLoader(str(mock_data_path)).load_users()
        assert len(users) == 2
        assert "gender_encoded" in users.columns

    def test_load_movies(self, mock_data_path):
        movies = MovieLensLoader(str(mock_data_path)).load_movies()
        assert len(movies) == 3
        assert "year" in movies.columns
        assert "genre_action" in movies.columns


class TestTimeSplit:

    def test_time_split_proportions(self):
        n = 1000
        ratings = pd.DataFrame({
            "user_id": np.random.randint(1, 100, n),
            "movie_id": np.random.randint(1, 50, n),
            "rating": np.random.randint(1, 6, n),
            "timestamp": np.arange(n),
            "datetime": pd.to_datetime(np.arange(n), unit="s"),
        })
        loader = MovieLensLoader.__new__(MovieLensLoader)
        train, val, test = loader.create_time_based_split(ratings, val_ratio=0.1, test_ratio=0.1)
        assert len(train) + len(val) + len(test) == n

    def test_time_split_ordering(self):
        n = 1000
        ratings = pd.DataFrame({
            "user_id": np.random.randint(1, 100, n),
            "movie_id": np.random.randint(1, 50, n),
            "rating": np.random.randint(1, 6, n),
            "timestamp": np.arange(n),
            "datetime": pd.to_datetime(np.arange(n), unit="s"),
        })
        loader = MovieLensLoader.__new__(MovieLensLoader)
        train, val, test = loader.create_time_based_split(ratings)
        assert train["timestamp"].max() <= val["timestamp"].min()
        assert val["timestamp"].max() <= test["timestamp"].min()


class TestImplicitFeedback:

    def test_implicit_threshold(self):
        ratings = pd.DataFrame({
            "user_id": [1, 1, 1, 1], "movie_id": [1, 2, 3, 4],
            "rating": [5, 4, 3, 2],
        })
        result = MovieLensLoader.__new__(MovieLensLoader).create_implicit_feedback(ratings, threshold=4.0)
        assert list(result["label"]) == [1, 1, 0, 0]


class TestFeatureCreation:

    def test_create_user_features(self):
        users = pd.DataFrame({
            "user_id": [1, 2, 3], "user_idx": [0, 1, 2],
            "gender_encoded": [0, 1, 0], "age": [25, 35, 45], "occupation": [5, 10, 15],
        })
        features = create_user_features(users, np.array([0, 1, 2]))
        assert features.shape == (3, 3)

    def test_create_movie_features(self):
        movies = pd.DataFrame({
            "movie_id": [1, 2, 3], "movie_idx": [0, 1, 2],
            "genre_action": [1, 0, 1], "genre_comedy": [0, 1, 0], "genre_drama": [1, 1, 0],
            "year": [1995, 2000, 2010], "num_genres": [2, 2, 1],
        })
        features = create_movie_features(movies, np.array([0, 1, 2]))
        assert features.shape[0] == 3

    def test_missing_user_features(self):
        users = pd.DataFrame({
            "user_id": [1], "user_idx": [0],
            "gender_encoded": [1], "age": [30], "occupation": [5],
        })
        features = create_user_features(users, np.array([0, 1]))
        assert features.shape == (2, 3)
        assert not np.any(np.isnan(features[1]))


class TestNegativeSampling:

    def test_sample_negative_items(self):
        positive_items = {0: [1, 2, 3], 1: [4, 5]}
        negatives = sample_negative_items(0, positive_items, 10, num_negatives=3)
        assert len(negatives) == 3
        assert all(item not in positive_items[0] for item in negatives)

    def test_sample_all_negative(self):
        positive_items = {0: [0, 1, 2, 3, 4, 5, 6, 7]}
        negatives = sample_negative_items(0, positive_items, 10, num_negatives=5)
        assert len(negatives) == 2
        assert set(negatives) == {8, 9}


class TestGetUserPositiveItems:

    def test_get_positive_items(self):
        interactions = pd.DataFrame({
            "user_idx": [0, 0, 0, 1, 1], "movie_idx": [1, 2, 3, 4, 5],
        })
        result = get_user_positive_items(interactions)
        assert set(result[0]) == {1, 2, 3}
        assert set(result[1]) == {4, 5}
