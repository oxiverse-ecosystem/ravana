"""Auditable equivalence for class heads grounded in the two-tier store."""
from __future__ import annotations

import re
import unicodedata
from collections import deque
from typing import Dict, Iterable, Set, Tuple

_ALIAS_RELATIONS = {"alias", "alias_of", "synonym", "synonym_of", "same_as",
                    "equivalent_to"}


def _head(value: str) -> str:
    words = re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKC", value or "").lower())
    if not words:
        return ""
    word = words[-1]
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("es") and word[:-2].endswith(
            ("ch", "sh", "ss", "x", "z")):
        return word[:-2]
    if (len(word) > 3 and word.endswith("s")
            and not word.endswith(("ss", "us", "is", "ws", "as"))):
        return word[:-1]
    return word


def _records(memory) -> Iterable[Tuple[str, str, str]]:
    for tier in ("semantic", "episodic"):
        records = getattr(memory, tier, {}) or {}
        values = records.values() if isinstance(records, dict) else records
        for fact in values:
            subject = getattr(fact, "subject", "")
            relation = getattr(fact, "relation", "")
            target = getattr(fact, "target", "")
            if subject and relation and target:
                yield str(subject), str(relation).lower(), str(target)


def _graph(memory):
    undirected: Dict[str, Set[str]] = {}
    parents: Dict[str, Set[str]] = {}
    aliases: Dict[str, Set[str]] = {}
    for subject, relation, target in _records(memory):
        child, parent = _head(subject), _head(target)
        if not child or not parent or child == parent:
            continue
        if relation == "is_a":
            undirected.setdefault(child, set()).add(parent)
            undirected.setdefault(parent, set()).add(child)
            parents.setdefault(child, set()).add(parent)
        elif relation in _ALIAS_RELATIONS:
            aliases.setdefault(child, set()).add(parent)
            aliases.setdefault(parent, set()).add(child)
    return undirected, parents, aliases


def _within(start: str, graph: Dict[str, Set[str]], limit: int) -> Dict[str, int]:
    distances = {start: 0}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if distances[node] >= limit:
            continue
        for nxt in graph.get(node, ()):
            if nxt not in distances:
                distances[nxt] = distances[node] + 1
                queue.append(nxt)
    return distances


def heads_equivalent(head_a: str, head_b: str, memory, k: int = 1) -> Tuple[bool, str]:
    """Return `(equivalent, reason)` using only normalized heads and stored edges.

    Store-derived graph matches are bounded by `k` hops from each input head. The
    undirected `is_a` neighborhood also recognizes two class targets sharing a stored
    member (for example, `gold is_a metal` and `gold is_a chemical element`).
    """
    a, b = _head(head_a), _head(head_b)
    if not a or not b:
        return False, "empty_head"
    if a == b:
        return True, "normalized_head"

    limit = max(0, int(k))
    undirected, parents, aliases = _graph(memory)
    if b in aliases.get(a, set()):
        return True, "store_alias"

    # A direct or bounded symmetric is_a path is evidence from the store itself.
    a_near = _within(a, undirected, limit)
    if b in a_near:
        return True, "is_a_path:%s" % "->".join(
            _shortest_path(a, b, undirected, a_near[b]))

    b_near = _within(b, undirected, limit)
    # A shared hypernym is directional: each head reaches a common is_a parent.
    a_ancestors = _within(a, parents, limit)
    b_ancestors = _within(b, parents, limit)
    shared_ancestors = (set(a_ancestors) & set(b_ancestors)) - {a, b}
    if shared_ancestors:
        ancestor = min(shared_ancestors,
                       key=lambda x: (a_ancestors[x] + b_ancestors[x], x))
        return True, "shared_hypernym:%s" % ancestor

    # Two class targets can also share a stored member, e.g. gold is_a metal and
    # gold is_a chemical element. Each branch is independently bounded by k.
    shared = {node for node in (set(a_near) & set(b_near)) - {a, b}
              if a in parents.get(node, ()) and b in parents.get(node, ())}
    if shared:
        node = min(shared, key=lambda x: (a_near[x] + b_near[x], x))
        return True, "is_a_shared_node:%s" % node
    return False, "no_store_path"


def _shortest_path(start: str, end: str, graph: Dict[str, Set[str]],
                   distance: int) -> Tuple[str, ...]:
    """Recover a deterministic shortest path for the audit reason."""
    queue = deque([(start, (start,))])
    seen = {start}
    while queue:
        node, path = queue.popleft()
        if node == end:
            return path
        if len(path) - 1 >= distance:
            continue
        for nxt in sorted(graph.get(node, ())):
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, path + (nxt,)))
    return (start, end)