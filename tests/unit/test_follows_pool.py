"""Follow-up pool: the question rate is a property of the pool, and the pool lied.

Measured basis (Switchboard, 197,489 utterances): questions are 5.36% of human
utterances, tag questions 0.047% (Jurafsky, Shriberg & Biasca 1997). The old
`follows` pool was four items and ALL FOUR were interrogative — so every follow-up
was a question by construction, no matter the context. RAVANA measured 33% on thin
answers.
"""
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[2]
for p in (PROJ, PROJ / "ravana" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ravana.chat.realizer_lexicon import _SEED_POOLS, RealizerLexicon  # noqa: E402


def test_pool_is_not_all_questions():
    pool = _SEED_POOLS["follows"]
    questions = [c for c in pool if c.rstrip().endswith("?")]
    assert len(pool) >= 8, "pool too small to avoid repeats"
    assert len(questions) / len(pool) <= 0.4, (
        "question share %d/%d — human base rate is 5.36%% of utterances"
        % (len(questions), len(pool)))


def test_no_repeat_within_three_turns():
    lx = RealizerLexicon()
    seen = [lx.realize("follows") for _ in range(6)]
    for i in range(3, len(seen)):
        assert seen[i] not in seen[i - 3:i], "repeated inside 3 turns: %r" % (seen,)


def test_pool_still_yields_text():
    lx = RealizerLexicon()
    for _ in range(5):
        assert lx.realize("follows").strip()
