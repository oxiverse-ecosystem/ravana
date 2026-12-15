"""A diversity penalty must never become a reward.

Root cause found by measurement: the curiosity selector stamped a selection with
``self._bg_learning_cycles if self._bg_learning_cycles > 0 else self.turn_count``
and then computed ``0.2 ** (current_turn - stamp)``. When the two domains
disagreed (a stamp of 12 chat turns read against cycle 1) the exponent was
NEGATIVE, and ``0.2 ** -11`` is ~49 million: every "recently selected" concept
got a 49-million-fold boost instead of a penalty. The live selector then
returned life/substance/water/philosophy on all four cycles.

The penalty is now a pure function of (step, stamp) and is tested directly.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))

from ravana.chat.web_learning import _recency_penalty


def test_penalty_never_exceeds_one():
    # A future stamp (other turn domain) must not reward the topic.
    for step in (0, 1, 5):
        for stamp in (step - 12, step, step + 12):
            assert 0 < _recency_penalty(step, stamp) <= 1.0, (step, stamp)


def test_penalty_decays_monotonically():
    # Older selection (smaller stamp) => smaller penalty on the current weight.
    step = 10
    values = [_recency_penalty(step, stamp) for stamp in (10, 9, 8, 7)]
    assert values == sorted(values, reverse=True), values
    assert values[0] > values[-1]


def test_fresh_selection_is_still_penalised():
    # Selecting a topic again immediately must be discouraged, not rewarded.
    assert _recency_penalty(5, 5) < 1.0
