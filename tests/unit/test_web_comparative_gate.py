"""PROMPT 3 verification: comparative web-answer gate must ACCEPT a correctly-
sourced snippet (it used to discard anything scoring below the absolute 1.5
floor). We mock the search engine so this test is deterministic and independent
of the flaky localhost:4000 gateway.
"""
import pytest


@pytest.fixture(scope="module")
def engine():
    from ravana.chat.engine import CognitiveChatEngine
    e = CognitiveChatEngine(dim=64, seed=42, baby_mode=True)
    return e


def _fake_result(snippet, url):
    return [{"url": url, "content": snippet, "title": "x"}]


def test_web_snippet_search_accepts_borderline_good_snippet(engine, monkeypatch):
    """A well-sourced encyclopedic snippet that scores just below the old 1.5
    absolute floor must still be selected (comparative, not absolute)."""
    from ravana.chat.models import CognitiveResponseContext

    class _FakeSearch:
        def search(self, term, max_results=6, local_only=False):
            return _fake_result(
                "the speed of light in vacuum is about 299,792,458 metres per second",
                "https://en.wikipedia.org/wiki/Speed_of_light")

    engine.search_engine = _FakeSearch()
    ctx = CognitiveResponseContext(
        subject="speed of light",
        raw_input="what is the speed of light",
        valence=0.5)
    best, term, attempted = engine._web_snippet_search(
        ["speed of light real", "speed of light science"], ctx, False, 1e18)
    assert attempted is True
    assert best is not None, "comparative gate discarded a valid sourced snippet"
    assert "299,792,458" in best
    # Source tagging must be stashed for the surfacer.
    assert engine._last_web_source == "Wikipedia"


def test_web_direct_answer_surfaces_source(engine, monkeypatch):
    """_web_direct_answer must return the snippet, keep provenance, and name the
    source only when the turn asks for one (recipient design, Phase 17)."""
    from ravana.chat.models import CognitiveResponseContext

    # The engine is internal-first by design: if a definition for the subject is
    # already stored, the web path declines and says so. The shared store holds
    # "speed of light" from earlier tests, so the test states its assumption
    # instead of depending on store emptiness (same pattern as Phase 13).
    monkeypatch.setenv("RAVANA_WEB_REFRESH_DEFS", "1")

    class _FakeSearch:
        def search(self, term, max_results=6, local_only=False):
            return _fake_result(
                "the speed of light in vacuum is about 299,792,458 metres per second",
                "https://en.wikipedia.org/wiki/Speed_of_light")

    engine.search_engine = _FakeSearch()
    ctx = CognitiveResponseContext(
        subject="speed of light",
        raw_input="what is the speed of light",
        valence=0.5)
    ctx.strategy = ""
    out = engine._web_direct_answer(ctx)
    assert out is not None, "web_direct_answer withheld a valid sourced snippet"
    text, strat = out
    assert "299,792,458" in text
    assert strat == "web_direct_answer"

    # POLICY CHANGE (Phase 17), deliberately pinned: recipient design says a
    # speaker asserts the content bare and names the source when the listener asks
    # for one. The provenance is still recorded on the engine -- it is simply not
    # spoken on a turn that never asked where the fact came from.
    assert "according to Wikipedia" not in text.lower(), (
        f"provenance spoken unprompted: {text!r}")
    assert getattr(engine, "_last_web_source", ""), "provenance was not recorded"

    # ...and the positive control: when the user DOES ask about sources, it is
    # named. Without this the "bare assertion" change would be untestable in the
    # other direction.
    ctx2 = CognitiveResponseContext(
        subject="speed of light",
        raw_input="where did you read that the speed of light is constant?",
        valence=0.5)
    ctx2.strategy = ""
    out2 = engine._web_direct_answer(ctx2)
    assert out2 is not None
    assert "according to" in out2[0].lower(), f"asked for a source, got: {out2[0]!r}"
