"""Precision on real pages, frozen as a fixture.

The 60-sentence gold set measures COVERAGE on clean sentences. It cannot say
whether what RAVANA stores from a live page is true, and an early version scored
60/60 while storing "Volcanic plateaus is_a produced by volcanic activity".

`tests/fixtures/extraction_precision.jsonl` holds 31 rows the learner actually
produced from 16 fixed articles, each hand-judged:

    accept  the stored (subject, relation, target) is a true, well-formed
            statement of what the sentence says
    reject  wrong subject, wrong relation, a clause stored as a noun phrase, a
            comparison stored as composition, or a truncated fragment

Baseline at freeze time: 23/31 = 74%.

The test re-runs the SAME admission path over each frozen sentence and scores
every row it produces. A row that is not in the fixture counts as a reject --
new output has to be justified, it does not inherit a verdict. This is what makes
the number a gate rather than a memory.
"""
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))
sys.path.insert(0, os.path.join(_ROOT, "ravana-v2", "src"))
sys.path.insert(0, os.path.join(_ROOT, "ravana_ml", "src"))

FIXTURE = os.path.join(_ROOT, "tests", "fixtures", "extraction_precision.jsonl")

#: Floor. 74% is the measured baseline; the gate allows small movement and
#: refuses a regression that trades precision for volume.
FLOOR = 0.70


class _Recording:
    def __init__(self):
        self.sentences = []

    def add_sentence(self, text, source="chat", pos_map=None):
        self.sentences.append(text)
        return 1


def _load():
    with open(FIXTURE, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def test_precision_on_frozen_page_rows():
    from ravana.chat.engine import CognitiveChatEngine
    from ravana.language.learned_props import extract_sentence

    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix="_prec_gate")
    eng.process_turn("hello")

    verdict = {}
    for rec in _load():
        verdict[(rec["sentence"], tuple(rec["row"]))] = rec["verdict"]

    kept = 0
    total = 0
    bad = []
    seen_sentences = set()
    for rec in _load():
        if rec["sentence"] in seen_sentences:
            continue
        seen_sentences.add(rec["sentence"])
        store = _Recording()
        eng._learned_props = store
        eng._learn_propositions_from_text(
            rec["sentence"], "fixture",
            topic=f"{rec['topic']} definition meaning explained")
        for sent in store.sentences:
            for row in extract_sentence(sent):
                total += 1
                ok = verdict.get((rec["sentence"], tuple(row))) == "accept"
                kept += bool(ok)
                if not ok:
                    bad.append(row)

    assert total, "the pipeline stored nothing from the frozen sample"
    precision = kept / total
    assert precision >= FLOOR, (
        f"precision {precision:.0%} ({kept}/{total}) below floor {FLOOR:.0%}; "
        f"unacceptable rows: {bad[:6]}")


def test_fixture_rows_stay_reachable():
    """A row judged acceptable must still be produced from its own sentence."""
    from ravana.chat.engine import CognitiveChatEngine
    from ravana.language.learned_props import extract_sentence

    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix="_prec_reach")
    eng.process_turn("hello")
    lost = []
    for rec in _load():
        if rec["verdict"] != "accept":
            continue
        store = _Recording()
        eng._learned_props = store
        eng._learn_propositions_from_text(
            rec["sentence"], "fixture",
            topic=f"{rec['topic']} definition meaning explained")
        rows = [r for s in store.sentences for r in extract_sentence(s)]
        if tuple(rec["row"]) not in [tuple(r) for r in rows]:
            lost.append(rec["row"])
    # Recall may drop a few as rules tighten; losing many means the gate is now
    # refusing knowledge it had already proved.
    assert len(lost) <= 6, f"{len(lost)} previously-acceptable rows lost: {lost[:6]}"
