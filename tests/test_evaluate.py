"""The metric arithmetic, checked by hand."""

from imgdedupe import evaluate


def test_a_perfect_prediction_scores_one():
    truth = {("a", "b"), ("b", "c")}
    score = evaluate.score_pairs(set(truth), truth)
    assert (score.precision, score.recall, score.f1) == (1.0, 1.0, 1.0)


def test_an_empty_prediction_scores_zero_recall_and_no_division_error():
    score = evaluate.score_pairs(set(), {("a", "b")})
    assert score.recall == 0.0 and score.f1 == 0.0 and score.predicted == 0


def test_half_the_truth_with_one_false_pair():
    score = evaluate.score_pairs({("a", "b"), ("x", "y")}, {("a", "b"), ("c", "d")})
    assert score.precision == 0.5 and score.recall == 0.5 and score.f1 == 0.5


def test_pairs_are_ordered_before_comparison():
    assert evaluate.normalise(("b", "a")) == ("a", "b")


def test_recall_at_uses_the_originals_name_from_the_query_name():
    distances = {"photo__resize50": {"photo": 4, "other": 20}}
    assert evaluate.recall_at(distances, 5) == 1.0
    assert evaluate.recall_at(distances, 3) == 0.0


def test_nearest_accuracy_counts_a_tie_as_a_miss():
    distances = {"photo__blur": {"photo": 6, "decoy": 6}}
    assert evaluate.nearest_accuracy(distances) == 0.0
    assert evaluate.nearest_accuracy({"photo__blur": {"photo": 6, "decoy": 9}}) == 1.0
