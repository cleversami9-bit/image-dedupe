"""A BK-tree over Hamming distances, and the brute-force loop it replaces.

Comparing every pair is O(n^2): 20,000 catalogue images is 200M comparisons. A
BK-tree indexes by distance instead: each node keeps one child per distinct
distance to its own key, and a lookup for radius r only descends into children
whose edge distance is within r of the query's distance to the node. For 64-bit
hashes and a radius of 10 the tree visits a small fraction of the nodes.

The tree is exact, not approximate: it returns the same neighbours as brute force,
which the tests check on random data.
"""
from __future__ import annotations

from collections import defaultdict


class Node:
    __slots__ = ("key", "items", "children")

    def __init__(self, key: int, item: str):
        self.key = key
        self.items: list[str] = [item]
        self.children: dict[int, "Node"] = {}


class BKTree:
    def __init__(self) -> None:
        self.root: Node | None = None
        self.size = 0
        self.comparisons = 0

    def add(self, key: int, item: str) -> None:
        self.size += 1
        if self.root is None:
            self.root = Node(key, item)
            return
        node = self.root
        while True:
            distance = (node.key ^ key).bit_count()
            self.comparisons += 1
            if distance == 0:
                node.items.append(item)
                return
            child = node.children.get(distance)
            if child is None:
                node.children[distance] = Node(key, item)
                return
            node = child

    def search(self, key: int, radius: int) -> list[str]:
        if self.root is None:
            return []
        found: list[str] = []
        stack = [self.root]
        while stack:
            node = stack.pop()
            distance = (node.key ^ key).bit_count()
            self.comparisons += 1
            if distance <= radius:
                found.extend(node.items)
            low, high = distance - radius, distance + radius
            for edge, child in node.children.items():
                if low <= edge <= high:
                    stack.append(child)
        return found


def brute_force(items: list[tuple[str, int]], threshold: int) -> list[tuple[str, str, int]]:
    found = []
    for i in range(len(items)):
        name_a, key_a = items[i]
        for j in range(i + 1, len(items)):
            name_b, key_b = items[j]
            distance = (key_a ^ key_b).bit_count()
            if distance <= threshold:
                found.append((name_a, name_b, distance))
    return found


def pairs_within(items: list[tuple[str, int]], threshold: int) -> list[tuple[str, str, int]]:
    """All pairs at or below the threshold, as (a, b, distance)."""
    tree = BKTree()
    keys: dict[str, int] = {}
    found: list[tuple[str, str, int]] = []
    for name, key in items:
        for other in tree.search(key, threshold):
            found.append((other, name, (keys[other] ^ key).bit_count()))
        keys[name] = key
        tree.add(key, name)
    return found


def group(pairs: list[tuple[str, str, int]], names: list[str]) -> list[list[str]]:
    """Union-find over the pairs: a chain of near-duplicates becomes one group."""
    parent = {name: name for name in names}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, _ in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    groups: dict[str, list[str]] = defaultdict(list)
    for name in names:
        groups[find(name)].append(name)
    return sorted((sorted(members) for members in groups.values() if len(members) > 1),
                  key=lambda members: members[0])
