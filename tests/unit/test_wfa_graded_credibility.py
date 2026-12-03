"""Tests for the default-off graded-credibility re-grading module."""
from __future__ import annotations

import os

import pytest

from ravana.chat import wfa_graded_credibility as gc
from ravana.chat import wfa_unsat_articulation as ua
from ravana.chat.source_evaluation import (
    ClaimContext, Decision, SourceStatus, TrustClass)


def _context(reliability=0.9, trust=TrustClass.DISCREDITED):
    src = SourceStatus(
        origin_id="wfa-internal://discredited/x", source_type="graded",
        reliability=reliability, trust_class=trust,
        credibility_token=None if trust is TrustClass.DISCREDITED else "credible")
    return ClaimContext(source=src, prior_decision=None, cue_present=False,
                        invalidated=trust is TrustClass.DISCREDITED,
                        familiarity=reliability)


@pytest.fixture
def flags(monkeypatch):
    monkeypatch.setenv(gc.FLAG, "0")
    monkeypatch.setenv(ua.FLAG, "0")
    for k in ("RAVANA_SOURCE_EVAL", "RAVANA_DURABLE_PROVENANCE",
              "RAVANA_PRIOR_ACT_TRACE"):
        monkeypatch.setenv(k, "0")


def test_default_off_is_inert(flags):
    assert gc.enabled() is False
    token, audit = gc.decide("a claim", _context(), "restricted",
                             rows=[{"evidence_authority": 0.9}])
    assert token is None and audit["applied"] is False
    assert "stored_reliability" not in audit


def test_laplace_grading_is_genuinely_graded():
    r_all, a_all = gc.graded_reliability([0.9, 0.9, 0.9])
    r_mix, a_mix = gc.graded_reliability([0.9, 0.6, 0.5])
    r_none, a_none = gc.graded_reliability([])
    assert r_all == pytest.approx(4 / 5)
    assert r_mix == pytest.approx(2 / 5)
    assert r_none == pytest.approx(1 / 3)
    assert a_none["empty_evidence_fallback"] is True
    assert a_all["n_high_authority"] == 3 and a_mix["n_sources"] == 3
    assert len({r_all, r_mix, r_none}) == 3


def test_authorities_read_from_stored_provenance_only():
    rows = [
        {"source_metadata": {"evidence_authority": 0.9}},
        {"evidence_authority": 0.5},
        {"source_metadata": {}, "source_status": "credible", "confidence": 0.9},
        {"evidence_authority": "not-a-number"},
    ]
    assert gc.authorities_from_provenance(rows) == [0.9, 0.5]


def test_regrade_preserves_every_trust_field_and_does_not_mutate():
    ctx = _context()
    out = gc.regrade_context(ctx, 0.25)
    assert out is not ctx
    assert out.source.reliability == 0.25
    assert out.source.origin_id == ctx.source.origin_id
    assert out.source.trust_class == ctx.source.trust_class
    assert out.source.credibility_token == ctx.source.credibility_token
    assert out.invalidated == ctx.invalidated
    assert out.prior_decision == ctx.prior_decision
    assert out.cue_present == ctx.cue_present
    assert ctx.source.reliability == 0.9       # input untouched


def test_regrade_clamps_out_of_range_values():
    assert gc.regrade_context(_context(), 5.0).source.reliability == 1.0
    assert gc.regrade_context(_context(), -1.0).source.reliability == 0.0


def test_delegates_to_unmodified_production_surface(monkeypatch, flags):
    monkeypatch.setenv(gc.FLAG, "1")
    monkeypatch.setenv(ua.FLAG, "1")
    token, audit = gc.decide("a claim", _context(), "restricted",
                             rows=[{"evidence_authority": 0.9},
                                   {"evidence_authority": 0.9}])
    assert audit["applied"] is True
    assert audit["stored_reliability"] == pytest.approx(0.75)
    assert token in ("endorse", "abstain")
    assert audit["inner"]["stored_confidence"] == pytest.approx(0.75)


def test_no_rows_leaves_reliability_untouched(flags, monkeypatch):
    monkeypatch.setenv(gc.FLAG, "1")
    monkeypatch.setenv(ua.FLAG, "1")
    token, audit = gc.decide("a claim", _context(reliability=0.1), "restricted")
    assert "stored_reliability" not in audit
    assert audit["inner"]["stored_confidence"] == 0.1


def test_integration_hook_is_opt_in(flags, monkeypatch):
    assert gc.integration_hook("c", _context(), "restricted") is None
    monkeypatch.setenv(gc.FLAG, "1")
    monkeypatch.setenv(ua.FLAG, "1")
    assert gc.integration_hook("c", _context(), "restricted",
                               enabled_flag=True) in ("endorse", "abstain")


def test_evaluator_never_uses_reliability_for_endorsement():
    """A high graded reliability cannot turn a discredited source into ENDORSE."""
    from ravana.chat.source_evaluation import evaluate_source
    ctx = gc.regrade_context(_context(reliability=1.0,
                                      trust=TrustClass.DISCREDITED), 1.0)
    verdict = evaluate_source("c", ctx)
    assert verdict.decision is Decision.ABSTAIN
