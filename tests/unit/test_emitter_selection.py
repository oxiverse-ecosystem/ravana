"""Selection test: the emitter must pick the slot value the QUERY is about.

The old rule was `hash(query) % len(pool)` — a determinism hack that returned the
same slot value regardless of what the user asked, so "what about my cat" and
"what about my job" could both surface the job. Selection is now evidence-based
(overlap with the query's content tokens) with a sorted tie-break so output stays
reproducible for a given state.
"""
from ravana.chat.generative_emitter import GenerativeEmitter


def _facts():
    return {
        "job": {"value": "nurse"},
        "cat": {"value": "pixel"},
        "garden": {"value": "tomatoes"},
    }


def test_fact_value_follows_the_query_not_a_hash():
    em = GenerativeEmitter(seed=0)
    cat = em._realize_slot("fact_value", {"query": "what did I say about my cat",
                                          "facts": _facts()})
    job = em._realize_slot("fact_value", {"query": "what is my job",
                                          "facts": _facts()})
    assert cat == "pixel", cat
    assert job == "nurse", job
    assert cat != job


def test_stance_topic_follows_the_query():
    em = GenerativeEmitter(seed=0)
    stances = {"coffee": {"polarity": 0.5}, "hiking": {"polarity": -0.4}}
    a = em._realize_slot("stance_topic", {"query": "how do I feel about hiking",
                                          "stances": stances})
    b = em._realize_slot("stance_topic", {"query": "my coffee habit",
                                          "stances": stances})
    assert a == "hiking" and b == "coffee"


def test_belief_text_follows_the_query():
    em = GenerativeEmitter(seed=0)
    beliefs = {"work": {"text": "work is a grind"},
               "music": {"text": "music is the whole point"}}
    got = em._realize_slot("belief_text", {"query": "why does music matter",
                                           "beliefs": beliefs})
    assert got == "music is the whole point", got


def test_selection_is_deterministic_for_a_given_state():
    em = GenerativeEmitter(seed=0)
    state = {"query": "what is my job", "facts": _facts()}
    vals = {em._realize_slot("fact_value", dict(state)) for _ in range(10)}
    assert len(vals) == 1, vals


def test_no_overlap_falls_back_deterministically():
    """With no query signal, the choice must still be stable (sorted), not random."""
    em = GenerativeEmitter(seed=0)
    state = {"query": "zzz", "facts": _facts()}
    vals = {em._realize_slot("fact_value", dict(state)) for _ in range(10)}
    assert len(vals) == 1, vals
    # and it must be a real value from the store, never invented
    assert vals.pop() in {"nurse", "pixel", "tomatoes"}


def test_attr_stays_consistent_with_the_value_it_pairs_with():
    em = GenerativeEmitter(seed=0)
    state = {"query": "what is my cat", "facts": _facts()}
    assert em._realize_slot("fact_value", dict(state)) == "pixel"
    assert em._realize_slot("fact_attr", dict(state)) == "cat"
