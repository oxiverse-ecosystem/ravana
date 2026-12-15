"""Tests for the three remaining-brain-failure fixes.

B1  Preamble fragment detector must not eat short answerable queries
    ("explain oxiverse", "define trust") — the hyper-cautious turn-end
    predictor false positive (mirror-image of Wernicke's anosognosia).
B2  Web-learned definitions must not leak non-linguistic code/script
    fragments ("Freestar.config.enabled_slots.push( ); ...") — the vmPFC/
    OFC source/reality-monitoring gap.
B3  `_is_word_salad(subject=None)` must not over-suppress a genuine
    definitional sentence — over-monitoring / false-alarm lesion.
"""
import os
import pytest

from ravana.chat.engine import CognitiveChatEngine
from ravana.chat.constants import _is_word_salad
from ravana.chat.web_learning import WebLearningMixin

_PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _has_conceptnet_ontology():
    """Check whether the prebuilt ConceptNet ontology pickle is available.

    The humor generator (bisociation) needs typed edges from ConceptNet to find
    cross-frame candidates. Without the ontology it gracefully abstains and only
    ever emits fallbacks, so a test asserting that *real* jokes get produced is
    measuring the absence of a build artifact rather than the generator. The
    ontology is not committed (data/conceptnet/ is gitignored), so this is
    always absent in CI. Mirrors the guard on
    tests/unit/test_chat_query_fixes.py::test_humor_grammar_agreement.
    """
    return os.path.exists(os.path.join(_PROJ, "data", "conceptnet", "ont.pkl"))


def _bare_engine():
    return CognitiveChatEngine.__new__(CognitiveChatEngine)


def _bare_web():
    """Bare WebLearningMixin with only the methods under test bound."""
    m = WebLearningMixin.__new__(WebLearningMixin)
    m._trace_enabled = False
    return m


# ── B1: preamble fragment must not eat answerable queries ──────────────────
def test_preamble_holds_fragment():
    eng = _bare_engine()
    assert eng._is_preamble_fragment("so") is True
    assert eng._is_preamble_fragment("by the way") is True


def test_preamble_does_not_eat_answerable_query():
    eng = _bare_engine()
    # Short imperative definition commands are complete speech acts.
    assert eng._is_preamble_fragment("explain oxiverse") is False
    assert eng._is_preamble_fragment("define trust") is False
    assert eng._is_preamble_fragment("what gravity") is False
    # Wh-questions are never fragments.
    assert eng._is_preamble_fragment("what is gravity") is False


def test_answerable_query_marker():
    eng = _bare_engine()
    assert eng._is_answerable_query("explain oxiverse") is True
    assert eng._is_answerable_query("define trust") is True
    assert eng._is_answerable_query("so") is False
    assert eng._is_answerable_query("by the way") is False


def test_answerable_query_interrogative_not_swallowed():
    # Round 2026-08-12T1234Z DEFECT 1: a complete opinion/wh- question ending
    # in "?" (e.g. "so what's your real read on X versus Y?") is an answerable
    # speech act and must NOT be disqualified. The old guard returned False for
    # ANY "?"-ended text, which let genuine questions fall through to the
    # preamble hold ("mm-hmm, what were you going to say?"). A bare "so" (no
    # "?") stays non-answerable; a "so"-led QUESTION (with "?") is answerable.
    eng = _bare_engine()
    assert eng._is_answerable_query("so") is False
    assert eng._is_answerable_query("so what's your real read on the hawk versus the blade, now you've heard all that?") is True
    # And therefore the preamble gate must not withhold it.
    assert eng._is_preamble_fragment("so what's your real read on the hawk versus the blade, now you've heard all that?") is False


# ── M9: preamble false-negative via dependency-closure ─────────────────────
# A real incomplete lead-in with NO cue word must still be held. Brain analog:
# completeness = satisfied open syntactic/semantic dependencies (verb
# subcategorization / valence; absence of a dangling coordinator), not a
# keyword list (Gregoromichelaki et al. 2020; Schlangen & Lascarides 2003).
def test_clause_complete_detects_open_dependency():
    eng = _bare_engine()
    # Incomplete: dangling coordinator / complementizer / copula.
    assert eng._is_clause_complete("and another thing") is False
    assert eng._is_clause_complete("the problem is that") is False
    assert eng._is_clause_complete("what I mean is") is False
    assert eng._is_clause_complete("because it rained") is False
    # Complete clauses (matrix verb / copula with closed dependency).
    assert eng._is_clause_complete("black holes bend spacetime") is True
    assert eng._is_clause_complete("the cat sat on the mat") is True
    assert eng._is_clause_complete("gravity pulls masses together") is True


def test_preamble_catches_cueless_fragment():
    eng = _bare_engine()
    # No cue word, but an open proposition -> still a preamble (the M9 fix).
    # Contract examples:
    assert eng._is_preamble_fragment("and another thing —") is True
    assert eng._is_preamble_fragment("the problem is that") is True
    assert eng._is_preamble_fragment("what I mean is") is True
    assert eng._is_preamble_fragment("the issue is that") is True
    assert eng._is_preamble_fragment("because of the way") is True
    # A complete clause must never be withheld.
    assert eng._is_preamble_fragment("black holes bend spacetime") is False
    assert eng._is_preamble_fragment("the cat sat on the mat") is False
    # Answerable queries still pass through (B1 regression).
    assert eng._is_preamble_fragment("explain oxiverse") is False
    assert eng._is_preamble_fragment("define trust") is False
    assert eng._is_preamble_fragment("what gravity") is False
    # Greetings remain complete social acts.
    assert eng._is_preamble_fragment("hi") is False


def test_preamble_allows_complete():
    # A complete clause (predicate + arguments filled) must never be withheld
    # as a preamble — even when it opens with a coordinator (the M9
    # dependency-closure fix keeps the go-signal on satisfied dependencies).
    eng = _bare_engine()
    assert eng._is_preamble_fragment("explain oxiverse") is False
    assert eng._is_preamble_fragment("i think gravity pulls") is False
    assert eng._is_preamble_fragment("so, gravity pulls things") is False
    assert eng._is_preamble_fragment("black holes bend spacetime") is False
    assert eng._is_preamble_fragment("the cat sat on the mat") is False


# ── B2: code/script fragments must be stripped / rejected ──────────────────
def test_looks_clean_rejects_code_fragment():
    wl = _bare_web()
    junk = "Freestar.config.enabled_slots.push( ); Trust psychology is the study of vulnerability."
    assert wl._definition_looks_clean(junk) is False
    # Pure code, no language.
    assert wl._definition_looks_clean("var x = function(){ return 1; }") is False
    # A clean definition is still clean.
    assert wl._definition_looks_clean(
        "Trust is the belief that others will not exploit your vulnerability.") is True


def test_strip_code_fragments_keeps_clean_part():
    wl = _bare_web()
    dirty = "Freestar.config.enabled_slots.push( ); Trust psychology is the study of how people decide to be vulnerable."
    clean = wl._strip_code_fragments(dirty)
    assert "Freestar" not in clean
    assert "push" not in clean
    assert "Trust psychology is" in clean
    # And the cleaned remainder is now considered clean.
    assert wl._definition_looks_clean(clean) is True


def test_strip_code_fragments_handles_html():
    wl = _bare_web()
    dirty = "<script>console.log('x')</script> Gravity is a fundamental force of attraction."
    clean = wl._strip_code_fragments(dirty)
    assert "<script>" not in clean
    assert "Gravity is a fundamental force" in clean


# ── B3: subject=None must not over-flag real definitions ───────────────────
def test_salad_subject_none_allows_definition():
    # A real definitional sentence must NOT be flagged as salad when no subject
    # is supplied (the over-monitoring / false-alarm lesion).
    real_def = ("The meaning of GRAVITY is the gravitational attraction between "
                "masses with mass.")
    assert _is_word_salad(real_def, subject=None) is False


def test_salad_subject_none_still_flags_garbage():
    # Genuinely degenerate text (no copula, no anchors) is still caught.
    assert _is_word_salad("pet pet pet semantic causal even great", subject=None) is True


# ── M7: FOK / web-garbage recall hardening (structural source-monitoring) ──
# A Markdown table, LaTeX expression, citation bracket, or bullet/number-list
# artefact is structurally NOT a proposition about the concept, yet the
# semantic coherence gate would happily store it. The vmPFC/mPFC reality
# monitor (Johnson, Hashtroudi & Lindsay 1993; Schnider; Hebscher et al. 2015)
# must judge structural plausibility, not just semantic fit.
def test_strip_drops_markdown_table():
    wl = _bare_web()
    dirty = ("Gravity is a fundamental force of attraction.\n"
             "| Property | Value |\n|----------|-------|\n| mass | 9.8 |\n")
    clean = wl._strip_code_fragments(dirty)
    assert "|" not in clean
    assert "Gravity is a fundamental force" in clean


def test_strip_drops_latex():
    wl = _bare_web()
    dirty = "Entropy is defined by $S = k_B \\ln \\Omega$ where k_B is Boltzmann's constant."
    clean = wl._strip_code_fragments(dirty)
    assert "$" not in clean
    assert "Entropy is defined by" in clean


def test_strip_drops_citation_brackets():
    wl = _bare_web()
    dirty = "Trust reduces uncertainty in cooperation [12] and builds reciprocity [34]."
    clean = wl._strip_code_fragments(dirty)
    assert "[" not in clean
    assert "Trust reduces uncertainty" in clean


def test_strip_drops_bullet_and_number_prefix():
    wl = _bare_web()
    dirty = "• gravity pulls masses together\n1) time dilates near mass\n- spacetime curves"
    clean = wl._strip_code_fragments(dirty)
    assert "•" not in clean and "*" not in clean
    assert "gravity pulls masses together" in clean
    assert "time dilates near mass" in clean
    assert "spacetime curves" in clean


def test_looks_clean_rejects_low_alpha_fragment():
    wl = _bare_web()
    # A table cell / symbol fragment with almost no alphabetic content.
    assert wl._definition_looks_clean("[[1,2],[3,4]] => 0.83*") is False
    assert wl._definition_looks_clean("| | x | y |\n|---|---|---|") is False
    # A clean definition still passes.
    assert wl._definition_looks_clean(
        "Trust is the belief that others will not exploit your vulnerability.") is True


def test_quality_penalizes_low_alpha():
    wl = _bare_web()
    clean = "Trust is a belief in others' reliability."
    junk = "| 0.83 | 12 |"
    assert wl._definition_quality(clean) > wl._definition_quality(junk)


# ── Contract-named M7 tests (regression-proofing) ──────────────────────────
def test_definition_rejects_tables_lists_math():
    # A candidate that is actually a Markdown table / LaTeX / citation list
    # must be rejected (structural source-monitoring, not semantic fit).
    wl = _bare_web()
    table = "| a | b |\n|---|---|\ngravity is a force"
    clean = wl._strip_code_fragments(table)
    assert "|" not in clean
    assert wl._definition_looks_clean(table) is False
    assert wl._definition_looks_clean(clean) is True
    # math / LaTeX residue
    assert wl._definition_looks_clean("Entropy is $S = k_B \\ln \\Omega$.") is False
    # citation-bracket residue
    assert wl._definition_looks_clean("Trust reduces uncertainty [12].") is False
    # bullet / numbered-list artefact
    assert wl._definition_looks_clean("• gravity pulls masses\n1) time dilates") is False


def test_definition_requires_copula():
    # A bare noun phrase with NO copula / defining verb must NOT be stored as a
    # definition (vmPFC/mPFC reality monitor: a retrieved 'memory' must assert
    # something). The store gate requires _definition_has_predicate.
    wl = _bare_web()
    wl._definitions = {}
    # Feed a no-copula fragment inside otherwise-normal text; the regex/heuristic
    # paths require a defining verb, so nothing is stored under the concept.
    wl._extract_definitions(
        "Gravitational attraction between masses. Gravity is the force that pulls things together.",
        "gravity")
    # The copula-bearing sentence WAS stored...
    assert "gravity" in wl._definitions
    # ...but a PURE no-copula NP on its own is never stored.
    wl2 = _bare_web()
    wl2._definitions = {}
    wl2._extract_definitions("gravitational attraction between masses", "gravity")
    assert "gravity" not in wl2._definitions
    # And the predicate helper itself gates correctly.
    assert wl._definition_has_predicate("gravitational attraction between masses") is False
    assert wl._definition_has_predicate("gravity is the force that pulls things") is True


def test_subject_cleaning_it_pronoun():
    from ravana.core.question_decomposition import QuestionAnalyzer
    # "it rain" should be cleaned to "rain", stripping the dummy pronoun "it"
    assert QuestionAnalyzer._clean_subject("it rain") == "rain"
    assert QuestionAnalyzer._clean_subject("it snows") == "snows"
    assert QuestionAnalyzer._clean_subject("it works") == "works"


def test_is_informational_query_why():
    # Instantiate a mock engine or bare engine to check _is_informational_query
    eng = _bare_engine()
    eng._concept_keywords = {"love": [1], "cats": [2], "dogs": [3]}
    eng._concept_labels = {"love", "cats", "dogs"}
    eng.QUESTION_WORDS = {"what", "who", "where", "when", "why", "how", "define", "explain", "describe", "tell me about"}
    eng.TOPIC_SKIP_WORDS = set()
    
    # "why does it rain" starts with "why", should be informational
    assert eng._is_informational_query("why does it rain", "rain") is True
    # "why do people fall in love" contains "love" but no personal pronouns, should be informational
    assert eng._is_informational_query("why do people fall in love", "love") is True
    # "how are cats and dogs different" contains "different", should be informational
    assert eng._is_informational_query("how are cats and dogs different", "cats") is True
    # "what is love" contains "love", should be informational
    assert eng._is_informational_query("what is love", "love") is True
    # personal/opinion query should NOT be informational
    assert eng._is_informational_query("do you love me", "you") is False


def test_wellbeing_descriptor_not_robotic():
    """Wellbeing answers are COMPOSED from live state, not drawn from a pool.

    Contract change (deliberate): the composer used to return one of four
    authored sentences picked with ``random.choice``. Those strings were
    removed in favour of a speech plan (state -> reciprocate) realized through
    grammatical constructions, so asserting the old literals would pin the
    template, not the behaviour. What must hold now:
      * no robotic/service phrasing,
      * a non-empty self-state plus a reciprocal question,
      * determinism for a fixed state (no dice roll), and
      * different valence produces different wording.
    """
    eng = _bare_engine()

    def _state_of(res):
        return res.split(".")[0].strip()

    for _ in range(10):
        res = eng._compose_wellbeing(0.3, 0.5)
        assert "processing today is a bit heavy" not in res
        assert "assist" not in res.lower() and "systems are operational" not in res
        assert _state_of(res).startswith("i'm")
        assert res.rstrip().endswith("?")           # reciprocity move present
        assert res == eng._compose_wellbeing(0.3, 0.5)   # deterministic

    low = eng._compose_wellbeing(0.2, 0.3)
    high = eng._compose_wellbeing(0.8, 0.6)
    assert _state_of(low) != _state_of(high)


@pytest.mark.skipif(not _has_conceptnet_ontology(),
                    reason="ConceptNet ontology (data/conceptnet/ont.pkl) not "
                           "available; humor bisociation needs typed edges to "
                           "produce non-fallback jokes")
def test_humor_generator_blocks_meta_and_conjugates():
    # The brain-faithful humor generator (bisociation + resolution gate) must:
    #   * never return None for an explicit "tell me a joke" request;
    #   * never reference META / self-referential concepts (artificial, friends,
    #     system, robot) -- humor must land with a human, not about being a bot;
    #   * when it produces a real (non-fallback) joke, it must name concrete
    #     concepts and not be word-salad.
    # The old test asserted a specific concept-keyword picker that the
    # graph/GloVe-based rewrite replaced; we now assert the genuine guarantee.
    from ravana.chat.engine import CognitiveChatEngine
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True)
    _META = ("artificial", "robot", "system", "algorithm", "i am a bot", "i'm a bot")
    real_jokes = 0
    for _ in range(8):
        res = eng._handle_humor("tell me a joke")
        assert res is not None, "humor generator returned None"
        low = res.lower()
        for m in _META:
            assert m not in low, f"joke referenced meta word {m!r}: {res!r}"
        # The graceful fallback ("my joke circuits are still warming up") is an
        # allowed abstain; a real joke must contain a recognizable concept word.
        if "warming up" not in low and "still loading" not in low and \
           "came out as a graph" not in low:
            real_jokes += 1
            # Real joke: should read as a coherent setup+punchline, not empty.
            assert len(res.split()) >= 4, f"joke too short / word-salad: {res!r}"
    # Over 8 stochastic draws we expect at least some real (non-fallback) jokes.
    assert real_jokes >= 1, "humor generator only ever produced fallbacks"


def test_decomp_grounded_requires_high_confidence():
    # _decomp_grounded should reject a decomposition if all sub-questions are answered with low confidence (< 0.5)
    eng = _bare_engine()
    eng._definitions = {}
    eng._concept_sources = {}
    
    decomp = type("MockDecomp", (), {
        "main_subject": "everything exist instead of nothing",
        "category": type("MockCat", (), {"value": "why"})(),
        "sub_questions": [
            type("MockSQ", (), {"id": 1, "is_answered": True, "answer": "confabulation about time", "confidence": 0.4})(),
        ]
    })()
    
    ctx = type("MockCtx", (), {
        "subject": "everything exist instead of nothing",
        "associated_concepts": []
    })()
    
    assert eng._decomp_grounded(ctx, decomp) is False


