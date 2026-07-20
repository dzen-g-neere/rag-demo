import math
import time

from ragdemo.metrics import mean_reciprocal_rank, recall_at_k, timer

EPSILON = 1e-9


def test_recall_at_k_all_hits():
    assert math.isclose(recall_at_k(["a", "b", "c"], {"a", "c"}), 1.0, abs_tol=EPSILON)


def test_recall_at_k_partial_hit():
    assert math.isclose(recall_at_k(["a", "b"], {"a", "z"}), 0.5, abs_tol=EPSILON)


def test_recall_at_k_empty_relevant_returns_zero():
    assert math.isclose(recall_at_k(["a"], set()), 0.0, abs_tol=EPSILON)


def test_mrr_first_hit_at_rank_two():
    assert math.isclose(mean_reciprocal_rank(["x", "a", "b"], {"a"}), 0.5, abs_tol=EPSILON)


def test_mrr_no_hit_returns_zero():
    assert math.isclose(mean_reciprocal_rank(["x", "y"], {"a"}), 0.0, abs_tol=EPSILON)


def test_timer_measures_positive_elapsed_time():
    with timer() as elapsed:
        time.sleep(0.01)
    assert elapsed[0] > 0
