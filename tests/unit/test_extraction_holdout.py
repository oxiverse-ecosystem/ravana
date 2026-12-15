"""Holdout precision: the number that is allowed to disagree with the fixture.

`test_extraction_precision.py` runs against rows that were judged AND tuned
against, so its 74% is an upper bound. This file runs the same machinery over a
sample that was frozen before any of the tuning rules existed, so it measures
generalisation.

Judged at freeze time: 13/21 = 62% (bogs, sand, desert, canyon, moraine pages).
The rows judged unacceptable are the interesting ones -- they name the classes the
tuned sample never contained:

    and silt | has_part | physical significance      fragment subject
    for bogs / of bogs | has_part | ...              fragment subject
    Sand grains | has_property | smaller             bare comparative
    unique water chemistry of fens | is_a | result   an effect is not a category
    deserts | made_of | weathering processes as ...   clause as composition
    word canyon | has_property | generally used ...   a comment about the WORD
"""
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))
sys.path.insert(0, os.path.join(_ROOT, "ravana-v2", "src"))
sys.path.insert(0, os.path.join(_ROOT, "ravana_ml", "src"))

FIXTURE = os.path.join(_ROOT, "tests", "fixtures", "extraction_holdout.jsonl")
FLOOR = 0.60


class _Recording:
    def __init__(self):
        self.n = []

    def add_sentence(self, text, source="chat", pos_map=None):
        self.n.append(text)
        return 1


def _load():
    with open(FIXTURE, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _score():
    from ravana.chat.engine import CognitiveChatEngine
    from ravana.language.learned_props import extract_sentence

    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix="_holdout_gate")
    eng.process_turn("hello")
    recs = _load()
    verdict = {(r["sentence"], tuple(r["row"])): r["verdict"] for r in recs}
    kept = total = 0
    bad = []
    seen = set()
    for rec in recs:
        if rec["sentence"] in seen:
            continue
        seen.add(rec["sentence"])
        store = _Recording()
        eng._learned_props = store
        eng._learn_propositions_from_text(
            rec["sentence"], "fixture",
            topic=f"{rec['topic']} definition meaning explained")
        for sent in store.n:
            for row in extract_sentence(sent):
                total += 1
                if verdict.get((rec["sentence"], tuple(row))) == "accept":
                    kept += 1
                else:
                    bad.append(row)
    return kept, total, bad


def test_holdout_precision_floor():
    kept, total, bad = _score()
    assert total, "nothing stored from the holdout sentences"
    precision = kept / total
    assert precision >= FLOOR, (
        f"holdout precision {precision:.0%} ({kept}/{total}) below {FLOOR:.0%}; "
        f"unacceptable: {bad[:6]}")


def test_holdout_fragment_subjects_are_gone():
    """Every fragment-subject row in the frozen sample must no longer be stored."""
    _, _, bad = _score()
    fragments = [r for r in bad if r[0].lower().split()[0] in
                 ("and", "or", "for", "of", "in", "on", "at", "by", "from",
                  "with", "to", "word", "term")]
    assert not fragments, f"fragment subjects still stored: {fragments}"
