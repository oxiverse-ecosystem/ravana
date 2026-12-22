"""Composition must be grounded in memory, typed by the learned schema, and free of templates.

Each test pins a stage of `composer.SetComposer` separately, because the whole point of the subsystem is
that no single stage is allowed to smuggle in authored knowledge: the type comes from a corpus schema,
the join comes from corpus statistics, and selection is competition rather than a fixed list.
"""
from __future__ import annotations

from ravana.chat.composer import DEFAULT_WEIGHTS, SetComposer, compose_for
from ravana.chat.corpus_schema import CorpusSchema


def _schema() -> CorpusSchema:
    texts = [
        "Activities such as hiking and painting are popular leisure activities.",
        "Instruments such as the violin and the clarinet are common.",
        "The dog and the cat are common pets.",
    ]
    return CorpusSchema().build(texts)


def _records():
    return [
        {"owner": "melanie", "text": "I went hiking with my sister last summer.",
         "session": 1},
        {"owner": "melanie", "text": "I took up painting during the winter.",
         "session": 2},
        {"owner": "melanie", "text": "My sister is called Sarah.", "session": 3},
        {"owner": "caroline", "text": "I play the violin every week.", "session": 1},
    ]


def test_compose_returns_only_memory_grounded_items():
    out = compose_for("What activities has Melanie done?", _records(), "melanie", k=5)
    assert out, "expected a composed list"
    for item in out.split(", "):
        assert item.lower() in " ".join(r["text"].lower() for r in _records())


def test_other_speakers_never_leak_into_the_answer():
    out = compose_for("What activities has Melanie done?", _records(), "melanie", k=5)
    assert "violin" not in out.lower()


def test_schema_type_orders_candidates_above_unrelated_ones():
    comp = SetComposer(_schema())
    q = "What activities has Melanie done?"
    hiking = comp.type_score(q, "hiking")
    sarah = comp.type_score(q, "sarah")
    assert hiking > 0.0
    assert hiking > sarah


def test_selection_suppresses_near_duplicates():
    comp = SetComposer(_schema())
    cands = {
        "hiking with my sister": {"support": 2.0, "last": 2.0},
        "hiking with sister": {"support": 1.0, "last": 2.0},
        "painting": {"support": 1.0, "last": 3.0},
    }
    chosen = comp.select("What activities has Melanie done?", cands, k=3)
    # the property is that a near-duplicate never takes the slot right after its twin
    assert not (chosen[0].startswith("hiking") and chosen[1].startswith("hiking")), chosen


def test_unknown_frame_still_answers_from_memory():
    comp = SetComposer(CorpusSchema())  # empty schema: nothing typed
    cands = {"painting": {"support": 2.0, "last": 2.0}, "sarah": {"support": 1.0, "last": 1.0}}
    chosen = comp.select("Tell me things about Melanie", cands, k=2)
    assert chosen, "an untyped question must still compose from support and recency"


def test_weights_default_when_no_fit_exists(tmp_path):
    missing = str(tmp_path / "nope.json")
    assert SetComposer.load_weights(missing) == DEFAULT_WEIGHTS


def test_weights_load_when_present(tmp_path):
    p = tmp_path / "w.json"
    p.write_text('{"schema": 2.5, "recency": 0.0}', encoding="utf-8")
    got = SetComposer.load_weights(str(p))
    assert got["schema"] == 2.5
    assert got["recency"] == 0.0
    assert got["support"] == DEFAULT_WEIGHTS["support"]


def test_separator_is_learned_from_corpus_statistics():
    assert SetComposer.learn_separator(["a, b, and c", "x, y, and z"]) == ", "
    assert SetComposer.learn_separator(["a; b; c", "x; y; z"]) == "; "
    assert SetComposer.learn_separator([]) == ", "


def test_compose_refuses_a_single_item_list():
    """A set question answered with one item is the failure this subsystem exists to fix."""
    comp = SetComposer(CorpusSchema())
    texts = ["I own a clarinet."]
    out = comp.compose("What instruments does Melanie play?", texts, {"clarinet"}, k=8)
    assert out == ""


def test_no_template_strings_in_module():
    """The module must not contain an answer template."""
    import inspect

    import ravana.chat.composer as mod
    src = inspect.getsource(mod)
    for banned in ("what i do know", "I don't know", "as an AI"):
        assert banned not in src
