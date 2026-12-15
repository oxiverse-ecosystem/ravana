"""Senses are separated by the CONTEXT a claim came from.

The falsifier was run before any of this was wired in
(`scripts/sense_selection_experiment.py`): leave-one-out nearest-centroid sense
selection over 19 polysemous words with imbalanced evidence.

    context-vector selection : 96/116 = 83%
    dominant-sense baseline  : 59/116 = 51%

That is the justification for storing an evidence-context vector per definition
and for selecting the sense a question's own context matches.

What the mechanism does NOT do, and the tests say so: a terse question carries
almost no context ("what is a bass?"), so selection falls through to the dominant
sense rather than inventing a match. A sense model that "succeeds" on questions
with no context would be guessing.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))
sys.path.insert(0, os.path.join(_ROOT, "ravana-v2", "src"))
sys.path.insert(0, os.path.join(_ROOT, "ravana_ml", "src"))
sys.path.insert(0, os.path.join(_ROOT, "scripts"))


def test_sense_selection_beats_the_dominant_baseline():
    from sense_selection_experiment import run
    assert run(verbose=False), (
        "context-vector selection did not beat 'always answer the dominant "
        "sense' by 10%; the design does not ship"
    )


def test_context_selects_the_matching_sense(tmp_path):
    from ravana.language.definition_store import DefinitionStore

    class _V:
        """Stand-in embedder: a sense is a small set of distinguishing words."""

        fish = {"lake", "fish", "water", "lure"}
        music = {"guitar", "band", "notes", "groove"}

        def __call__(self, words):
            f = len(set(words) & self.fish)
            m = len(set(words) & self.music)
            return [float(f), float(m), 0.01]

    v = _V()
    st = DefinitionStore(root=str(tmp_path))
    st.add("bass", "a fish", source="chat", ctx=v(["lake", "lure"]))
    st.add("bass", "an instrument", source="chat", ctx=v(["guitar", "groove"]))

    text, ambiguous = st.select_by_context("bass", v(["lake", "water", "fish"]))
    assert not ambiguous and text == "a fish", (text, ambiguous)

    text, ambiguous = st.select_by_context("bass", v(["guitar", "band"]))
    assert not ambiguous and text == "an instrument", (text, ambiguous)


def test_no_context_falls_through_to_the_dominant_sense(tmp_path):
    from ravana.language.definition_store import DefinitionStore

    st = DefinitionStore(root=str(tmp_path))
    st.add("bass", "a fish", source="chat", ctx=[1.0, 0.0])
    st.add("bass", "an instrument", source="chat", ctx=[0.0, 1.0])
    st.add("bass", "a fish", source="chat")          # reinforcement

    # A question with no usable context must not "select": answering a sense
    # here would be a guess dressed as understanding.
    text, ambiguous = st.select_by_context("bass", None)
    assert text is None and not ambiguous
    assert st.best("bass") == "a fish"


def test_near_tie_is_reported_as_ambiguous(tmp_path):
    from ravana.language.definition_store import DefinitionStore

    st = DefinitionStore(root=str(tmp_path))
    st.add("seal", "a sea animal", source="chat", ctx=[1.0, 1.0])
    st.add("seal", "a wax closure", source="chat", ctx=[1.0, 1.0])
    text, ambiguous = st.select_by_context("seal", [1.0, 1.0])
    assert text is None and ambiguous


def test_context_round_trips_through_the_append_only_log(tmp_path):
    from ravana.language.definition_store import DefinitionStore

    st = DefinitionStore(root=str(tmp_path))
    st.add("bank", "a financial institution", source="chat", ctx=[0.5, 0.5])
    again = DefinitionStore(root=str(tmp_path))
    cands = [c for c in again.alternatives("bank") if c.get("ctx")]
    assert cands and cands[0]["ctx"] == [0.5, 0.5]
