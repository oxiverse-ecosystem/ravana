"""Hand-labelled conformance sample for store-grounded class equivalence.

This fixed sample has 58 labelled head pairs (34 positives, 24 negatives), including
regular plural pairs, stored is_a paths, shared hypernyms, shared members, and unrelated
heads. It is a hand-labelled conformance sample, not a population-random estimate.
Each pair gets an isolated in-memory graph; this probe does not instantiate an engine,
write a persistent store, or call save().
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[1]
for path in (PROJ, PROJ / "ravana" / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from ravana.language.class_equivalence import heads_equivalent  # noqa: E402
from ravana.language.memory_tiers import Fact, TwoTierMemory  # noqa: E402


def _case(a, b, expected, edges=(), k=1):
    return {"a": a, "b": b, "expected": expected, "edges": edges, "k": k}


CASES = [
    _case("metals", "metal", True),
    _case("elements", "element", True),
    _case("cities", "city", True),
    _case("batteries", "battery", True),
    _case("boxes", "box", True),
    _case("watches", "watch", True),
    _case("dishes", "dish", True),
    _case("classes", "class", True),
    _case("governments", "government", True),
    _case("proteins", "protein", True),
    _case("policies", "policy", True),
    _case("countries", "country", True),
    _case("rocks", "rock", True),
    _case("substances", "substance", True),
    _case("plants", "plant", True),
    _case("organisms", "organism", True),
    _case("universities", "university", True),
    _case("books", "book", True),
    _case("rivers", "river", True),
    _case("antibiotics", "antibiotic", True),
    _case("groups", "group", True),
    _case("molecules", "molecule", True),
    _case("trees", "tree", True),
    _case("cells", "cell", True),
    _case("iron", "metal", True, [("iron", "is_a", "metal")]),
    _case("gold", "chemical element", True,
          [("gold", "is_a", "a chemical element")]),
    _case("metal", "chemical element", True,
          [("metal", "is_a", "a chemical element")]),
    _case("car", "truck", True,
          [("car", "is_a", "vehicle"), ("truck", "is_a", "vehicle")]),
    _case("sparrow", "eagle", True,
          [("sparrow", "is_a", "bird"), ("eagle", "is_a", "bird")]),
    _case("oak", "plant", True, [("oak", "is_a", "plant")]),
    _case("metal", "chemical element", True,
          [("gold", "is_a", "metal"), ("gold", "is_a", "chemical element")]),
    _case("silver", "substance", True,
          [("silver", "is_a", "metal"), ("metal", "is_a", "substance")], k=2),
    _case("mineral", "material", True,
          [("mineral", "is_a", "physical substance"),
           ("material", "is_a", "physical substance")]),
    _case("rose", "flower", True, [("rose", "is_a", "flower")]),
    _case("gold", "platinum", False),
    _case("acid", "base", False),
    _case("dog", "cat", False),
    _case("planet", "star", False),
    _case("element", "compound", False),
    _case("state", "country", False),
    _case("enzyme", "protein", False),
    _case("volcano", "mountain", False),
    _case("democracy", "republic", False),
    _case("river", "ocean", False),
    _case("body", "cell", False),
    _case("bacterium", "virus", False),
    _case("antibiotic", "antibody", False),
    _case("insulin", "glucose", False),
    _case("photosynthesis", "respiration", False),
    _case("paper", "book", False),
    _case("element", "elemental", False),
    _case("metal", "metalloid", False),
    _case("plant", "animal", False),
    _case("data", "information", False),
    _case("bird", "fish", False),
    _case("mountain", "valley", False),
    _case("chemical", "physical", False),
    _case("city", "citizen", False),
]


def _wilson(successes, total, z=1.959963984540054):
    if total == 0:
        return [None, None]
    p = successes / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denom
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def main():
    assert len(CASES) >= 40, "the labelled sample must contain at least 40 pairs"
    tp = fp = fn = tn = 0
    errors = []
    for row in CASES:
        memory = TwoTierMemory()
        for subject, relation, target in row["edges"]:
            fact = Fact(subject, relation, target, 0.9, {}, ["labelled-fixture"], 1, 1)
            memory.semantic[(subject, relation, target)] = fact
        predicted, reason = heads_equivalent(row["a"], row["b"], memory, row["k"])
        expected = row["expected"]
        if expected and predicted:
            tp += 1
        elif predicted:
            fp += 1
        elif expected:
            fn += 1
        else:
            tn += 1
        if predicted != expected:
            errors.append({"a": row["a"], "b": row["b"], "expected": expected,
                           "predicted": predicted, "reason": reason})

    precision_n = tp + fp
    recall_n = tp + fn
    print(json.dumps({
        "labelled_pairs": len(CASES),
        "positive_labels": tp + fn,
        "negative_labels": tn + fp,
        "confusion": {"TP": tp, "FP": fp, "FN": fn, "TN": tn},
        "precision": {
            "estimate": round(tp / precision_n, 4) if precision_n else None,
            "denominator": precision_n,
            "wilson_95_ci": _wilson(tp, precision_n),
        },
        "recall": {
            "estimate": round(tp / recall_n, 4) if recall_n else None,
            "denominator": recall_n,
            "wilson_95_ci": _wilson(tp, recall_n),
        },
        "errors": errors,
    }, indent=2))


if __name__ == "__main__":
    main()