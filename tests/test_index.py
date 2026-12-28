"""The tree must be exact. An approximate index that misses a neighbour is worse
than a slow loop, because the miss is silent."""

import random

from imgdedupe import index


def test_the_tree_finds_exactly_what_brute_force_finds():
    generator = random.Random(7)
    items = [(f"i{n}", generator.getrandbits(64)) for n in range(200)]
    for radius in (0, 2, 6, 10):
        assert sorted(index.pairs_within(items, radius)) == sorted(index.brute_force(items, radius))


def test_a_radius_of_zero_finds_only_identical_hashes():
    items = [("a", 5), ("b", 5), ("c", 6)]
    assert index.pairs_within(items, 0) == [("a", "b", 0)]


def test_grouping_follows_a_chain():
    pairs = [("a", "b", 3), ("b", "c", 4)]
    assert index.group(pairs, ["a", "b", "c", "d"]) == [["a", "b", "c"]]


def test_grouping_returns_only_groups_of_two_or_more():
    assert index.group([], ["a", "b"]) == []


def test_grouping_handles_a_star():
    pairs = [("a", "b", 1), ("a", "c", 1), ("a", "d", 1)]
    assert index.group(pairs, ["a", "b", "c", "d"]) == [["a", "b", "c", "d"]]


def test_the_tree_counts_its_comparisons():
    tree = index.BKTree()
    for name, key in [("a", 0), ("b", 2 ** 63), ("c", 1)]:
        tree.search(key, 4)
        tree.add(key, name)
    assert tree.comparisons > 0 and tree.size == 3


def test_an_empty_tree_finds_nothing():
    assert index.BKTree().search(123, 10) == []
