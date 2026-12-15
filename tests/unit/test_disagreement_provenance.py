"""A "sources disagree" annotation must name sources that actually disagree.

Measured defect: a chat-taught definition ("zorblat is a small green bird") was
annotated against a row captured from an unrelated web sentence ("small blue
device"), so the reply reported a disagreement no source makes. The annotator
now requires each competing target to carry evidence that is judgeable AND
names the subject -- positive evidence, unlike the read gates which fail open.
"""
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))

import pytest

from ravana.language.learned_props import LearnedProps


class _Stub:
    def __init__(self, props, subject):
        self._learned_props = props
        self._last_subject = subject

    def _extract_topic(self, text, activated):
        return (self._last_subject, text)


@pytest.fixture()
def make_engine(tmp_path):
    from ravana.chat.engine import CognitiveChatEngine

    def _build(rows, subject="zorblat"):
        store_dir = os.path.join(str(tmp_path), "data")
        os.makedirs(store_dir, exist_ok=True)
        with open(os.path.join(store_dir, "props_learned.jsonl"), "w",
                  encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        props = LearnedProps(root=str(tmp_path))
        stub = _Stub(props, subject)
        return lambda response: CognitiveChatEngine._annotate_disagreements(
            stub, response, subject)
    return _build


def _row(subject, target, evidence, source="web"):
    return {"subject": subject, "relation": "is_a", "target": target,
            "evidence": evidence, "source": source}


def test_grounded_disagreement_is_reported(make_engine):
    annotate = make_engine([
        _row("zorblat", "small green bird", "zorblat is a small green bird"),
        _row("zorblat", "small blue device", "zorblat is a small blue device"),
    ])
    out = annotate("zorblat is a small green bird.")
    assert "disagree" in out.lower(), out


def test_ungrounded_conflict_is_not_reported(make_engine):
    # The second row's evidence is about a different entity entirely, so it
    # must not be presented as a competing source.
    annotate = make_engine([
        _row("zorblat", "small green bird", "zorblat is a small green bird"),
        _row("zorblat", "small blue device",
             "the toolkit is a small blue device"),
    ])
    out = annotate("zorblat is a small green bird.")
    assert "disagree" not in out.lower(), out


def test_single_source_never_annotates(make_engine):
    annotate = make_engine([
        _row("zorblat", "small green bird", "zorblat is a small green bird"),
    ])
    out = annotate("zorblat is a small green bird.")
    assert "disagree" not in out.lower(), out
