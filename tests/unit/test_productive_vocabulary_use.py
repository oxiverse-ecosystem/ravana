"""Productive use of a learned word must not recite its definition."""
import os
import sys

os.environ.setdefault("RAVANA_OFFLINE", "1")
PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (PROJ, os.path.join(PROJ, "ravana", "src")):
    sys.path.insert(0, p)

from ravana.chat.engine import CognitiveChatEngine


def _engine():
    import uuid
    return CognitiveChatEngine(data_dir=os.path.join(PROJ, "weights"),
                               user_suffix="produse_" + uuid.uuid4().hex[:8])


def test_functional_definition_is_rebound_into_new_construction():
    e = _engine()
    e.process_turn("a zorblat is a small blue device that measures air pressure")
    out = (e.process_turn("use the word zorblat in a sentence") or "").strip()
    assert "zorblat" in out.lower()
    assert out.lower().startswith("zorblat "), out
    # The definitional copula + head NP must not be echoed.
    assert "is a small blue device" not in out.lower(), out
    # A different predicate carries the functional content.
    assert "measures air pressure" in out.lower(), out


def test_second_word_also_gets_a_new_construction():
    e = _engine()
    e.process_turn("a marrowlight is a lamp that glows only in deep water")
    out = (e.process_turn("use the word marrowlight in a sentence") or "").strip()
    assert out.lower().startswith("marrowlight "), out
    assert "glows only in deep water" in out.lower(), out
    assert "is a lamp" not in out.lower(), out


def test_non_functional_definition_fails_closed_to_definition():
    e = _engine()
    e.process_turn("a quindle is the feeling of waiting for rain")
    out = (e.process_turn("use the word quindle in a sentence") or "").strip()
    # No functional clause to rebind: must fall through, never invent content.
    assert "quindle" in out.lower(), out
    assert "feeling of waiting for rain" in out.lower(), out


def test_untaught_word_is_still_declined():
    e = _engine()
    out = (e.process_turn("use the word flibbertigibbet in a sentence") or "").strip()
    assert "flibbertigibbet" in out.lower(), out
    assert not out.lower().startswith("flibbertigibbet "), out
    assert any(p in out.lower() for p in (
        "solid grasp", "firm handle", "i don't really know",
        "honestly not sure about", "i'm not sure about",
        "clear read on", "not totally sure", "outside what i know")), out


def test_two_identical_requests_produce_two_distinct_constructions():
    e = _engine()
    e.process_turn("a zorblat is a small blue device that measures air pressure")
    q = "use the word zorblat in a sentence"
    a1 = (e.process_turn(q) or "").strip()
    a2 = (e.process_turn(q) or "").strip()
    assert a1 != a2, (a1, a2)
    assert a1.lower().startswith("zorblat "), a1
    assert "called zorblat" in a2.lower(), a2
    # Neither echoes the definition.
    for out in (a1, a2):
        assert "is a small blue device" not in out.lower(), out


def test_paraphrases_all_deploy_the_learned_word():
    e = _engine()
    e.process_turn("a zorblat is a small blue device that measures air pressure")
    queries = [
        "make a sentence with zorblat",
        "give me an example using the word zorblat",
        "write a sentence using zorblat",
    ]
    for q in queries:
        out = (e.process_turn(q) or "").strip().lower()
        assert "zorblat" in out, (q, out)
        assert "measures air pressure" in out, (q, out)
        assert "can't physically" not in out, (q, out)
        assert "noted" not in out, (q, out)


def test_cue_selects_semantically_matching_construction():
    from ravana.chat.models import CognitiveResponseContext
    e = _engine()
    e._term_exposures = {"zorblat": 1}
    definition = "a small blue device that measures air pressure"
    cases = {
        "what does a zorblat do": "measures air pressure",
        "what is a zorblat part of": "part of a device",
        "what is a zorblat like": "small and blue",
    }
    for q, expected in cases.items():
        ctx = CognitiveResponseContext(subject="zorblat", raw_input=q)
        result = e._productive_use_response(ctx, "zorblat", definition)
        assert result is not None, q
        out = result[0].lower()
        assert "zorblat" in out, (q, out)
        assert expected in out, (q, out)
        assert "is a small blue device that" not in out, (q, out)


def test_locative_cue_selects_locative_frame():
    e = _engine()
    e.process_turn("a marrowlight is a lamp that glows only in deep water")
    out = (e.process_turn("where is a marrowlight") or "").strip().lower()
    assert out.startswith("marrowlight "), out
    assert "found in deep water" in out, out
    assert "you mentioned" not in out, out


def test_cue_mapping_is_deterministic():
    from ravana.chat.response_gen import extract_construction_cue
    assert extract_construction_cue("what does a zorblat do") == "FUNCTION"
    assert extract_construction_cue("what is a zorblat part of") == "PART_WHOLE"
    assert extract_construction_cue("where is a marrowlight") == "LOCATIVE"
    assert extract_construction_cue("what is a zorblat like") == "PROPERTY"
    assert extract_construction_cue("use the word zorblat in a sentence") == "NONE"


def test_learned_association_can_override_builtin_frame():
    from ravana.chat.models import CognitiveResponseContext
    e = _engine()
    e._term_exposures = {"zorblat": 1}
    definition = "a small blue device that measures air pressure"
    ctx = CognitiveResponseContext(subject="zorblat",
                                   raw_input="what does a zorblat do")
    before = e._productive_use_response(ctx, "zorblat", definition)[0]
    assert before.lower().startswith("zorblat measures"), before
    # A learned association for a competing frame must win deterministically.
    table = e._cue_frame_table()
    table.setdefault(("FUNCTION", "zorblat"), {})["PROPERTY"] = 5.0
    after = e._productive_use_response(ctx, "zorblat", definition)[0]
    assert "small and blue" in after.lower(), after


def test_cue_frame_association_survives_state_roundtrip():
    e = _engine()
    table = e._cue_frame_table()
    table.setdefault(("FUNCTION", "zorblat"), {})["PROPERTY"] = 5.0
    state = e.syntactic_assembly.get_state()
    restored = type(e.syntactic_assembly)()
    restored.set_state(state)
    assert restored.cue_frame_weights[("FUNCTION", "zorblat")]["PROPERTY"] == 5.0


def test_listener_grounding_signal_maps_observable_behaviour():
    e = _engine()
    cases = {
        "no, that's not what i meant": -0.7,   # repair demand (no flag set)
        "you got it wrong": -0.7,               # repair demand
        "thanks, that helps": 0.5,               # acknowledgment
        "tell me more about that": 0.5,          # continuation
        "the weather is nice today": 0.0,        # no evidence
    }
    for text, expected in cases.items():
        got = e._listener_grounding_signal(text)
        assert got == expected, (text, got, expected)
    # An explicit correction flag is a high-precision override.
    e.user_model.detected_correction_type = "direct"
    assert e._listener_grounding_signal("whatever") == -1.0


def test_repair_demotes_chosen_frame_and_lifts_alternatives():
    e = _engine()
    table = e._cue_frame_table()
    table.setdefault(("FUNCTION", "zorblat"), {})["FUNCTION"] = 1.0
    e._last_cue_frame = ("zorblat", "FUNCTION", "FUNCTION")
    e.user_model.detected_correction_type = None
    e.process_turn("no, that's wrong")
    row = e._cue_frame_table()[("FUNCTION", "zorblat")]
    assert row["FUNCTION"] < 1.0, row
    assert row.get("PROPERTY", 0.0) > 0.0, row


def test_neutral_turn_does_not_strongly_reinforce():
    e = _engine()
    table = e._cue_frame_table()
    table.setdefault(("FUNCTION", "zorblat"), {})["FUNCTION"] = 1.0
    e._last_cue_frame = ("zorblat", "FUNCTION", "FUNCTION")
    e.process_turn("the weather is nice today")
    row = e._cue_frame_table()[("FUNCTION", "zorblat")]
    assert abs(row["FUNCTION"] - 1.0) <= 0.01, row
