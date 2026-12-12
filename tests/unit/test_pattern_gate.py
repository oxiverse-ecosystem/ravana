"""Pattern gating: Snowball's per-pattern threshold, fitted and evaluated separately.

Measured (P61): per-relation gating failed three times here, per-PATTERN spreads precision
4.78x (acomp|ADJ 0.227 ... prep_to 0.957). These tests pin the parts that make the result
trustworthy - the dev/test discipline and the unseen-pattern policy.
"""
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[2]
for p in (PROJ, PROJ / "ravana" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ravana.language.pattern_gate import fit_table, keep  # noqa: E402


def test_threshold_drops_a_bad_pattern():
    rows = [{"pattern": "acomp|ADJ", "label": 0}] * 3 + [{"pattern": "acomp|ADJ", "label": 1}]
    table = fit_table(rows)
    assert table["acomp|ADJ"]["precision"] == 0.25
    assert keep("acomp|ADJ", table)[0] is False


def test_threshold_keeps_a_good_pattern():
    rows = [{"pattern": "nsubj|prep_to|NOUN", "label": 1}] * 4
    table = fit_table(rows)
    assert keep("nsubj|prep_to|NOUN", table)[0] is True


def test_low_support_is_not_gated():
    # one lucky label must not become a rule
    rows = [{"pattern": "rare|NOUN", "label": 1}]
    table = fit_table(rows)
    assert table["rare|NOUN"]["keep"] is False   # support < 3


def test_unseen_pattern_is_kept_by_default():
    # a gate fitted on 408 labels has no evidence against a pattern it never saw
    assert keep("never|seen|NOUN", {})[0] is True


def test_unseen_policy_is_explicit():
    ok, why = keep("never|seen|NOUN", {}, unseen="drop")
    assert ok is False and "unseen" in why
