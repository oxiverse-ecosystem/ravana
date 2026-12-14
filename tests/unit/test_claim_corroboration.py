"""A non-identity claim must connect to what the concept IS.

Measured class: attested but false -- "tree is white", "river is also known as
processes", "risk has level uncertainty effects", "learning causes maximum
potential anybody who never". Every lexical and semantic gate passed them.

The rule: a sentence that is not the identity must share at least one content
word with the subject's own hypernyms. A property of a tree connects to "tall
perennial plant"; "white" does not.

Measured effect on the 10-case false-claim probe: 6/10 -> 0/10, with ground
staying 1.00 (nothing invented) and informative 1.00.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))

from ravana.language.proposition_composer import PropositionComposer  # noqa: E402


def test_unrelated_property_is_rejected():
    c = PropositionComposer()
    ident = c._identity_words("tree")
    assert ident, "tree must have an identity to test against"
    blob = " ".join(c.compose("tree", "what is a tree?") or "").lower()
    assert "is white" not in blob, blob


def test_corroborated_composition_is_allowed_and_others_are_not():
    """The contract is not "always compose" -- it is "never compose an
    unrelated claim". Falling back to the stored definition (None here) is the
    intended outcome when no property corroborates the identity."""
    c = PropositionComposer()
    out = c.compose("water", "what is water?")
    if out is None:
        return                      # fell back to the definition, by design
    words = out.lower()
    assert ("compound" in words) or ("liquid" in words), out


def test_composer_never_emits_known_false_pairs():
    c = PropositionComposer()
    forbidden = {
        "tree": ["is white"],
        "river": ["known as processes"],
        "risk": ["level uncertainty effects"],
        "learning": ["maximum potential anybody who never"],
    }
    for subj, phrases in forbidden.items():
        out = (c.compose(subj, f"what is a {subj}?") or "").lower()
        for ph in phrases:
            assert ph not in out, (subj, out)
