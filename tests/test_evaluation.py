"""Tests for evaluation metrics."""

import pytest
import numpy as np

from src.evaluation.metrics import (
    recall_at_k, precision_at_k, ndcg_at_k, hit_rate_at_k,
    reciprocal_rank, average_precision, Evaluator, EvaluationMetrics,
)


class TestRecallAtK:

    def test_perfect_recall(self):
        assert recall_at_k([1, 2, 3, 4, 5], {1, 2, 3}, 5) == 1.0

    def test_partial_recall(self):
        assert recall_at_k([1, 2, 6, 7, 8], {1, 2, 3, 4}, 5) == 0.5

    def test_zero_recall(self):
        assert recall_at_k([5, 6, 7, 8, 9], {1, 2, 3}, 5) == 0.0

    def test_empty_ground_truth(self):
        assert recall_at_k([1, 2, 3], set(), 5) == 0.0

    def test_k_smaller_than_predicted(self):
        assert recall_at_k([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], {1, 2, 6}, 3) == pytest.approx(2 / 3)


class TestPrecisionAtK:

    def test_perfect_precision(self):
        assert precision_at_k([1, 2, 3, 4, 5], {1, 2, 3, 4, 5, 6}, 5) == 1.0

    def test_partial_precision(self):
        assert precision_at_k([1, 2, 6, 7, 8], {1, 2, 3, 4}, 5) == 0.4

    def test_zero_precision(self):
        assert precision_at_k([5, 6, 7, 8, 9], {1, 2, 3}, 5) == 0.0


class TestNDCGAtK:

    def test_perfect_ndcg(self):
        assert ndcg_at_k([1, 2, 3, 4, 5], {1, 2, 3}, 5) == 1.0

    def test_zero_ndcg(self):
        assert ndcg_at_k([5, 6, 7, 8, 9], {1, 2, 3}, 5) == 0.0

    def test_empty_ground_truth(self):
        assert ndcg_at_k([1, 2, 3], set(), 5) == 0.0

    def test_single_relevant_item_first(self):
        assert ndcg_at_k([1, 2, 3, 4, 5], {1}, 5) == 1.0


class TestHitRateAtK:

    def test_hit(self):
        assert hit_rate_at_k([1, 2, 3, 4, 5], {3}, 5) == 1.0

    def test_miss(self):
        assert hit_rate_at_k([1, 2, 3, 4, 5], {6, 7}, 5) == 0.0

    def test_miss_just_outside_k(self):
        assert hit_rate_at_k([1, 2, 3, 4, 5, 6], {6}, 5) == 0.0


class TestReciprocalRank:

    def test_first_position(self):
        assert reciprocal_rank([1, 2, 3], {1}) == 1.0

    def test_second_position(self):
        assert reciprocal_rank([1, 2, 3], {2}) == 0.5

    def test_no_relevant(self):
        assert reciprocal_rank([1, 2, 3], {6, 7}) == 0.0

    def test_multiple_relevant_first_counts(self):
        assert reciprocal_rank([1, 2, 3, 4, 5], {2, 4}) == 0.5


class TestAveragePrecision:

    def test_perfect_ap(self):
        assert average_precision([1, 2, 3, 4, 5], {1, 2, 3}) == 1.0

    def test_alternating(self):
        expected = (1 + 2 / 3 + 3 / 5) / 3
        assert average_precision([1, 0, 2, 0, 3], {1, 2, 3}) == pytest.approx(expected)

    def test_empty_ground_truth(self):
        assert average_precision([1, 2, 3], set()) == 0.0


class TestEvaluator:

    def test_evaluate_single_user(self):
        metrics = Evaluator(k_values=[5], num_items=10).evaluate(
            {0: [1, 2, 3, 4, 5]}, {0: {1, 3}}
        )
        assert metrics.recall[5] == 1.0

    def test_evaluate_multiple_users(self):
        metrics = Evaluator(k_values=[5]).evaluate(
            {0: [1, 2, 3, 4, 5], 1: [5, 6, 7, 8, 9]},
            {0: {1, 2}, 1: {1, 2}},
        )
        assert metrics.recall[5] == pytest.approx(0.5)

    def test_coverage(self):
        metrics = Evaluator(k_values=[3], num_items=10).evaluate(
            {0: [1, 2, 3], 1: [1, 4, 5]}, {0: {1}, 1: {4}},
        )
        assert metrics.coverage == 0.5


class TestEvaluationMetricsDataclass:

    def test_to_dict(self):
        m = EvaluationMetrics()
        m.recall = {5: 0.5}
        m.precision = {5: 0.3}
        m.ndcg = {5: 0.6}
        m.hit_rate = {5: 0.8}
        m.mrr = 0.5
        m.map_score = 0.4
        m.coverage = 0.7
        d = m.to_dict()
        assert d["recall@5"] == 0.5
        assert d["mrr"] == 0.5

    def test_str_representation(self):
        m = EvaluationMetrics()
        m.recall = {10: 0.5}
        m.precision = {10: 0.3}
        m.ndcg = {10: 0.6}
        m.hit_rate = {10: 0.8}
        m.mrr = 0.5
        assert "Recall" in str(m)
