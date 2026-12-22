"""Attribute classes INDUCED from the conversation, replacing a 224-literal hand-written table.

Why this file exists. `participant_recall.ATTRS` is ten categories with 224 authored words (activity,
employment, education, …). Every `class_hit`, every class-cue boost and the `_class_answers` path read
from it, so a question phrased with a word nobody wrote (`what does Melanie get up to?`) gets no class at
all, while the table's presence is exactly the "hardcoded, not learned" that the project forbids.

What replaces it, learned from the stream with no labels:

  * the engine already stores, for a reply turn, the question it answered (`prev_question`); that
    adjacency is a free (cue → value) observation pair
  * cues and values are stemmed tokens; two cues are the SAME CLASS when they take the same values more
    often than chance, measured as Jaccard over their value sets with a support floor
  * two values are the same class transitively through the cues that take them
  * a class is named after its highest-support cue, with an `auto_<n>` fallback, so nothing is named by
    hand and an unnamed class is visible rather than hidden

`match()` returns the class whose cues best overlap a question, with the overlap count as the score, so a
caller can require more than one cue before trusting it.
"""
from __future__ import annotations

import json
import os
import re
from typing import Dict, Iterable, List, Sequence, Set, Tuple

_TOKEN = re.compile(r"[a-z][a-z'-]{2,}")

_FUNC = frozenset("""the a an this that these those my our his her their some any and or but if then than what
which who whom when where why how do does did have has had is are was were am be been being will would could
should can may might must i we you he she it they them its there here with about of to in on at for from by as
not no yes very really so too just also still even only all both each every more most less least many much
other another such own same either neither nor per into over under between during before after above below off
out up down again further once now however therefore because while said says say make made get got go went come
came take took give gave know knew think thought want wanted""".split())


def stem(w: str) -> str:
    """Minimal, rule-free stem: strip the plural/gerund/past endings when long enough to keep a root."""
    w = w.lower()
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 5 and w.endswith("ing"):
        return w[:-3]
    if len(w) > 4 and w.endswith("ed"):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _stems(text: str) -> Set[str]:
    return {stem(w) for w in _TOKEN.findall(str(text).lower()) if w not in _FUNC}


def induce(records: Iterable[dict], min_value_support: int = 2,
           min_overlap: int = 1, jaccard: float = 0.5,
           max_class_size: int = 0, values_per_cue: int = 0
           ) -> Dict[str, Tuple[Set[str], Set[str]]]:
    """Cluster the conversation's own (question cue → reply value) pairs into classes.

    Records that carry a `prev_question` string supply the pairs; nothing else is needed and nothing is
    authored. A conversation with no such adjacency yields no classes, which is the honest outcome.
    """
    cue_vals: Dict[str, Set[str]] = {}
    recs = list(records)
    pairs_from_field = 0
    for i, r in enumerate(recs):
        pq = r.get("prev_question")
        cues_text = pq if isinstance(pq, str) and pq.strip() else ""
        if not cues_text and i > 0:
            # No stored question text (the engine discards it at ingest), so use the distributional
            # substitute that survives: the immediately preceding turn. A reply follows its prompt in
            # the stream even when the prompt was never kept.
            prev = recs[i - 1].get("text") or ""
            if prev:
                cues_text = str(prev)
        if not cues_text:
            continue
        if isinstance(pq, str) and pq.strip():
            pairs_from_field += 1
        cues = _stems(cues_text)
        vals = _stems(r.get("text") or "")
        if not cues or not vals:
            continue
        # `vals - cues` drops answer tokens that merely repeat the question; when the answer IS a
        # question word (SQuAD: "what year?" -> "1994", "which team?" -> "the Yankees") that leaves
        # nothing, so fall back to the answer itself rather than discarding the observation
        rem = vals - cues
        for c in cues:
            cue_vals.setdefault(c, set()).update(rem or vals)

    # drop values that barely occur: they cannot support a class
    vfreq: Dict[str, int] = {}
    for vals in cue_vals.values():
        for v in vals:
            vfreq[v] = vfreq.get(v, 0) + 1
    for c in list(cue_vals):
        cue_vals[c] = {v for v in cue_vals[c] if vfreq[v] >= 1}

    if values_per_cue:
        # a cue's value set on a large corpus is dominated by rare coincidences; keep the values it
        # prefers most (highest cross-cue frequency) so the set describes the cue, not the corpus
        for c in cue_vals:
            vs = sorted(cue_vals[c], key=lambda v: -vfreq.get(v, 0))[:values_per_cue]
            cue_vals[c] = set(vs)
    else:
        cues_all = list(cue_vals)
        cue_vals = {c: cue_vals[c] for c in cues_all}
    cues = sorted(cue_vals, key=lambda c: -len(cue_vals[c]))[:400]
    seen: Set[str] = set()
    classes: Dict[str, Tuple[Set[str], Set[str]]] = {}
    n = 0
    for c in cues:
        if c in seen:
            continue
        group = [c]
        seen.add(c)
        vals_c = cue_vals[c]
        for other in cues:
            if other in seen or other == c:
                continue
            inter = len(vals_c & cue_vals[other])
            uni = len(vals_c | cue_vals[other]) or 1
            if inter >= min_overlap and inter / uni >= jaccard:
                group.append(other)
                seen.add(other)
        values: Set[str] = set()
        for g in group:
            values |= cue_vals[g]
        values = {v for v in values if vfreq[v] >= min_value_support}
        if not values:
            continue
        # a class larger than a person could hold in mind is a topic blob, not an attribute class;
        # `max_class_size=0` keeps everything so the caller decides
        if max_class_size and len(values) > max_class_size:
            continue
        n += 1
        key = group[0] if len(group[0]) > 2 else f"auto_{n}"
        classes[key] = (set(group), values)
    return classes


def match(question: str, classes: Dict[str, Tuple[Set[str], Set[str]]]) -> Tuple[str, int]:
    """Best-overlapping class for a question, with its overlap count (0 means no class)."""
    qs = _stems(question)
    if not qs or not classes:
        return "", 0
    best_k, best_n = "", 0
    for k, (cues, _) in classes.items():
        n = len(qs & cues)
        if n > best_n:
            best_k, best_n = k, n
    return best_k, best_n


def members(classes: Dict[str, Tuple[Set[str], Set[str]]], key: str) -> Set[str]:
    return set(classes.get(key, (set(), set()))[1])


def cues(classes: Dict[str, Tuple[Set[str], Set[str]]], key: str) -> Set[str]:
    return set(classes.get(key, (set(), set()))[0])


def save(classes: Dict[str, Tuple[Set[str], Set[str]]], path: str) -> None:
    """Persist the induced classes so the answer path does not re-induce them per call."""
    payload = {k: {"cues": sorted(v[0]), "values": sorted(v[1])} for k, v in classes.items()}
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    os.replace(tmp, path)


def load(path: str) -> Dict[str, Tuple[Set[str], Set[str]]]:
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            raw = json.load(fh)
        return {k: (set(v.get("cues") or ()), set(v.get("values") or ()))
                for k, v in raw.items()}
    except Exception:
        return {}
