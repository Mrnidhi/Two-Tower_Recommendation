"""Tests for Two-Tower model architecture."""

import pytest
import torch
import torch.nn as nn
import tempfile
from pathlib import Path

from src.models.towers import UserTower, ItemTower, TwoTowerModel, create_two_tower_model


class TestUserTower:

    @pytest.fixture
    def user_tower(self):
        return UserTower(input_dim=10, embedding_dim=32, hidden_layers=[64, 32],
                         dropout_rate=0.1, activation="relu")

    def test_output_shape(self, user_tower):
        out = user_tower(torch.randn(8, 10))
        assert out.shape == (8, 32)

    def test_output_normalized(self, user_tower):
        out = user_tower(torch.randn(8, 10))
        norms = torch.norm(out, p=2, dim=1)
        assert torch.allclose(norms, torch.ones(8), atol=1e-5)

    def test_different_batch_sizes(self, user_tower):
        user_tower.eval()
        for bs in [1, 4, 16, 64]:
            assert user_tower(torch.randn(bs, 10)).shape == (bs, 32)

    def test_with_categorical_features(self):
        tower = UserTower(input_dim=10, embedding_dim=32, hidden_layers=[64, 32],
                          categorical_features={"category": 10, "subcategory": 5})
        out = tower(torch.randn(8, 10), {
            "category": torch.randint(0, 10, (8,)),
            "subcategory": torch.randint(0, 5, (8,)),
        })
        assert out.shape == (8, 32)

    def test_gradient_flow(self, user_tower):
        x = torch.randn(4, 10, requires_grad=True)
        user_tower(x).sum().backward()
        assert x.grad is not None and not torch.all(x.grad == 0)


class TestItemTower:

    @pytest.fixture
    def item_tower(self):
        return ItemTower(input_dim=15, embedding_dim=32, hidden_layers=[64, 32],
                         use_content_embedding=False)

    def test_output_shape(self, item_tower):
        assert item_tower(torch.randn(8, 15)).shape == (8, 32)

    def test_output_normalized(self, item_tower):
        norms = torch.norm(item_tower(torch.randn(8, 15)), p=2, dim=1)
        assert torch.allclose(norms, torch.ones(8), atol=1e-5)

    def test_with_content_embedding(self):
        tower = ItemTower(input_dim=15, embedding_dim=32, hidden_layers=[64, 32],
                          use_content_embedding=True, content_embedding_dim=768)
        out = tower(torch.randn(8, 15), content_embeddings=torch.randn(8, 768))
        assert out.shape == (8, 32)


class TestTwoTowerModel:

    @pytest.fixture
    def model(self):
        return TwoTowerModel(
            UserTower(input_dim=10, embedding_dim=32, hidden_layers=[64, 32]),
            ItemTower(input_dim=15, embedding_dim=32, hidden_layers=[64, 32],
                      use_content_embedding=False),
            temperature=0.1,
        )

    def test_forward_pass(self, model):
        out = model(
            {"numerical": torch.randn(8, 10), "categorical": {}},
            {"numerical": torch.randn(8, 15), "categorical": {}},
        )
        assert out["user_embedding"].shape == (8, 32)
        assert out["item_embedding"].shape == (8, 32)
        assert out["similarity"].shape == (8,)

    def test_in_batch_negative_loss(self, model):
        out = model(
            {"numerical": torch.randn(8, 10), "categorical": {}},
            {"numerical": torch.randn(8, 15), "categorical": {}},
            compute_loss=True,
        )
        assert out["loss"].ndim == 0 and out["loss"].item() >= 0

    def test_get_user_embeddings(self, model):
        emb = model.get_user_embeddings({"numerical": torch.randn(4, 10), "categorical": {}})
        assert emb.shape == (4, 32)
        norms = torch.norm(emb, p=2, dim=1)
        assert torch.allclose(norms, torch.ones(4), atol=1e-5)

    def test_save_load_model(self, model):
        model.eval()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "model.pth"
            torch.manual_seed(42)
            original = model.get_user_embeddings(
                {"numerical": torch.randn(4, 10), "categorical": {}}
            )
            model.save_model(str(path))

            new_model = TwoTowerModel(
                UserTower(input_dim=10, embedding_dim=32, hidden_layers=[64, 32]),
                ItemTower(input_dim=15, embedding_dim=32, hidden_layers=[64, 32],
                          use_content_embedding=False),
                temperature=0.1,
            )
            new_model.load_model(str(path))
            new_model.eval()

            torch.manual_seed(42)
            loaded = new_model.get_user_embeddings(
                {"numerical": torch.randn(4, 10), "categorical": {}}
            )
            assert torch.allclose(original, loaded, atol=1e-4)


class TestCreateTwoTowerModel:

    def test_create_from_config(self):
        model = create_two_tower_model({
            "embedding_dim": 64,
            "user_tower": {"input_dim": 20, "hidden_layers": [128, 64]},
            "item_tower": {"input_dim": 30, "hidden_layers": [128, 64], "use_content_embedding": False},
            "temperature": 0.05,
        })
        assert isinstance(model, TwoTowerModel)
        assert model.temperature == 0.05

    def test_default_values(self):
        assert isinstance(create_two_tower_model({}), TwoTowerModel)


class TestEmbeddingQuality:

    @pytest.fixture
    def trained_model(self):
        model = TwoTowerModel(
            UserTower(input_dim=10, embedding_dim=32, hidden_layers=[32]),
            ItemTower(input_dim=10, embedding_dim=32, hidden_layers=[32],
                      use_content_embedding=False),
            temperature=0.1,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        for _ in range(10):
            out = model(
                {"numerical": torch.randn(16, 10), "categorical": {}},
                {"numerical": torch.randn(16, 10), "categorical": {}},
                compute_loss=True,
            )
            optimizer.zero_grad()
            out["loss"].backward()
            optimizer.step()
        return model

    def test_similar_users_similar_embeddings(self, trained_model):
        trained_model.eval()
        base = torch.randn(1, 10)
        emb1 = trained_model.get_user_embeddings({"numerical": base, "categorical": {}})
        emb2 = trained_model.get_user_embeddings(
            {"numerical": base + 0.01 * torch.randn(1, 10), "categorical": {}}
        )
        assert torch.sum(emb1 * emb2) > 0.9

    def test_embedding_variance(self, trained_model):
        trained_model.eval()
        emb = trained_model.get_user_embeddings(
            {"numerical": torch.randn(100, 10), "categorical": {}}
        )
        assert torch.var(emb) > 0.01
