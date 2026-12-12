"""Pattern-level precision gate (Snowball-style pos/(pos+neg) thresholds).

Why this exists
---------------
Three mechanisms failed to lift the gates bar: feature families, type constraints, clause
attribution. The consistent signal across all three was that per-RELATION is the wrong
unit - "is_a" spans 0.33 to 0.83 depending on how it was extracted. Snowball's actual
result was per-PATTERN (Agichtein & Gravano 2000; Snowball 2000): keep a pattern only if
pos/(pos+neg) >= tau.

Measured on the 408 hand labels, with the syntactic configuration now recorded per triple:

    nsubj|acomp|ADJ          n=22  precision 0.227   (adjective as a property - junk)
    appos|appos|NOUN         n=14  precision 0.286
    nsubj|dobj|PROPN         n=25  precision 0.920
    nsubj|prep_to|NOUN       n=23  precision 0.957

A 4.78x spread, which is why gating by pattern works where gating by relation did not.

Every table must be FITTED ON A DEV SPLIT and evaluated on held-out labels. Fitting and
evaluating on the same rows would be the leakage that makes this class of result look
better than it is.
"""
from __future__ import annotations

import json
from collections import defaultdict
from typing import Dict, Iterable, Optional, Sequence, Tuple

TAU = 0.80
MIN_SUPPORT = 3


def fit_table(rows: Iterable[dict], tau: float = TAU,
              min_support: int = MIN_SUPPORT) -> Dict[str, dict]:
    """rows: [{'pattern', 'label'}]. Returns pattern -> {pos, n, precision, keep}."""
    cells: Dict[str, list] = defaultdict(lambda: [0, 0])
    for r in rows:
        pat = r.get("pattern") or ""
        if not pat:
            continue
        cells[pat][1] += 1
        cells[pat][0] += int(bool(r.get("label")))
    table = {}
    for pat, (pos, n) in cells.items():
        p = pos / n if n else 0.0
        table[pat] = {"pos": pos, "n": n, "precision": round(p, 4),
                      "keep": bool(n >= min_support and p >= tau)}
    return table


def keep(pattern: str, table: Dict[str, dict], unseen: str = "keep") -> Tuple[bool, str]:
    """Whether a triple with this pattern may be stored.

    `unseen` decides the fate of a pattern absent from the table. It defaults to "keep"
    because a gate fitted on 408 labels has no evidence against a pattern it never saw, and
    dropping the unseen would make the filter's behaviour depend on label coverage rather
    than on the text.
    """
    cell = table.get(pattern or "")
    if cell is None:
        return (unseen == "keep"), "unseen:" + unseen
    return cell["keep"], "tau"


def save_table(table: Dict[str, dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"tau": TAU, "min_support": MIN_SUPPORT, "patterns": table}, fh,
                  indent=1, sort_keys=True)


def load_table(path: str) -> Optional[Dict[str, dict]]:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh).get("patterns", {})
    except Exception:
        return None
