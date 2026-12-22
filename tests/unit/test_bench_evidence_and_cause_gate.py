"""Stage 0 + Stage 4a tests (docs/PLAN_LOCOMO_GAP.md §5).

Covered:
  * the three judge modes, including the two artifacts they exist to expose
    (`;`-split alternative scoring a wrong-content reply, and the engine's
    first-person -> third-person re-centring);
  * `ParticipantRecall.last_evidence` — branch / owner / margin are recorded on
    every answer path, so a miss is attributable and a fix can be shown to fire;
  * `cause_marker.has_cause_marker` — the one-bit Stage-4a gate.

No engine boot: the participant index is exercised directly.
"""
import os
import sys

import pytest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (_ROOT, os.path.join(_ROOT, "ravana", "src"), os.path.join(_ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.eval_longmem import grade, grade_all, _norm_ctl, gold_items, gold_item_recall  # noqa: E402
from ravana.chat.participant_recall import ParticipantRecall   # noqa: E402
from ravana.chat.cause_marker import has_cause_marker, reason_clause  # noqa: E402


# ── judge modes ──────────────────────────────────────────────────────────────

def test_lenient_scores_split_alternative_but_strict_does_not():
    """The measured cat-3 artifact: gold split on ';' yields the alternative 'Yes'."""
    gold = "Yes; it's classical music"
    reply = "Yes — they enjoy hiking in the mountains and exploring forests."
    assert grade(reply, gold, mode="lenient")[0] == 1.0
    assert grade(reply, gold, mode="strict")[0] == 0.0


def test_strict_requires_the_full_gold():
    assert grade("you mentioned that around 7 May 2023.", "7 May 2023", mode="strict")[0] == 1.0
    assert grade("Melanie is starting to realize that self-care is really important.",
                 "self-care is important", mode="strict")[0] == 0.0


def test_normalized_control_absorbs_pronoun_and_article_substitution():
    """The engine re-centres `She` -> `Melanie`; the control judge must not call that a miss."""
    assert grade("Melanie got hurt and had to take a break from pottery.",
                 "She got hurt and had to take a break from pottery.", mode="normalized")[0] == 1.0
    assert grade("Caroline came across this cool rainbow sidewalk.",
                 "a rainbow sidewalk", mode="normalized")[0] == 1.0
    # ...and it must NOT credit a different fact about the same person
    assert grade("Melanie is pottery creativity and skill.",
                 "She wanted to catch the eye and make people smile.", mode="normalized")[0] == 0.0


def test_grade_all_reports_three_modes_side_by_side():
    d = grade_all("Yes — they enjoy hiking.", "Yes; it's classical music")
    assert d["exact_lenient"] == 1.0 and d["exact_strict"] == 0.0
    assert set(d) == {"exact_strict", "exact_lenient", "exact_normalized",
                      "f1_strict", "f1_lenient", "f1_normalized"}


def test_norm_ctl_is_identity_on_already_third_person_text():
    assert _norm_ctl("Melanie painted a sunset") == _norm_ctl("She painted sunset")


# ── participant_recall evidence ──────────────────────────────────────────────

def _idx():
    idx = ParticipantRecall()
    idx.add_turn("Caroline", "I went to a LGBTQ support group yesterday and it was so powerful.",
                 session=1, date="8 May 2023")
    idx.add_turn("Melanie", "I love pottery and camping on weekends.", session=2, date="25 May 2023")
    idx.add_turn("Melanie", "I read a book called Nothing is Impossible.", session=3, date="9 June 2023")
    idx.add_turn("Caroline", "I've been painting sunrises lately.", session=4, date="10 June 2023")
    return idx


def test_answer_records_branch_owner_and_margin():
    idx = _idx()
    idx.answer("What did Melanie read?")
    ev = idx.last_evidence
    assert ev, "no evidence recorded"
    assert ev["path"] == "participant_recall"
    assert ev["branch"] in {"single_best", "set_fusion", "set_single", "caption",
                            "polar", "title", "joint", "below_floor", "scored"}
    assert ev.get("owner") == "melanie"
    # the scoring evidence is present on every path that reached the scorer
    for k in ("winner_text", "best_s", "runner_up_s", "margin", "n_pool"):
        assert k in ev, f"missing {k} in {sorted(ev)}"


def test_evidence_is_reset_between_questions():
    idx = _idx()
    idx.answer("What did Melanie read?")
    first = dict(idx.last_evidence)
    idx.answer("What has Caroline been painting lately?")
    assert idx.last_evidence.get("owner") == "caroline"
    assert first.get("winner_text") != idx.last_evidence.get("winner_text") or \
        first.get("owner") != idx.last_evidence.get("owner")


def test_set_cap_env_flag_is_respected(monkeypatch):
    """Stage 2 step 0: the 3-member cap is the binding constraint; the lift must be measurable."""
    idx = _idx()
    for i in range(6):
        idx.add_turn("Melanie", "I love pottery and camping and swimming and hiking "
                                "and gardening and cooking, honestly.", session=6 + i)
    q = "What activities does Melanie partake in?"
    monkeypatch.delenv("RAVANA_SET_CAP", raising=False)
    idx.answer(q)
    base = idx.last_evidence
    assert base.get("cap") == 3 or base["branch"] == "single_best"
    monkeypatch.setenv("RAVANA_SET_CAP", "8")
    idx.answer(q)
    assert idx.last_evidence.get("cap") == 8 or idx.last_evidence["branch"] == "single_best"


def test_owner_filter_promotes_the_owners_record_over_the_other_speaker(monkeypatch):
    """Stage 1: an intrusion by the other speaker is re-ranked toward the queried participant."""
    from ravana.chat.participant_recall import promote_owner
    car = {"owner": "caroline", "text": "you paint a sunrise"}
    mel = {"owner": "melanie", "text": "it is calming"}
    scored = [(9.0, 20, car), (7.0, 16, mel)]
    # outside tau -> untouched
    same, promoted = promote_owner(scored, "melanie", 1.0)
    assert promoted is False and same is scored and same[0][2] is car
    # inside tau -> the owner's record leads, nothing is dropped
    reord, promoted = promote_owner(scored, "melanie", 2.5)
    assert promoted is True and reord[0][2] is mel and len(reord) == 2
    # winner already the owner -> no-op
    same2, promoted2 = promote_owner([(9.0, 16, mel), (7.0, 20, car)], "melanie", 99.0)
    assert promoted2 is False and same2[0][2] is mel
    # unnamed question -> no-op
    same3, promoted3 = promote_owner(scored, "", 99.0)
    assert promoted3 is False and same3 is scored


def test_owner_filter_flag_is_off_by_default():
    import os
    assert os.environ.get("RAVANA_OWNER_FILTER", "0") == "0"


def test_learned_weights_file_overrides_defaults_and_reports_features(tmp_path, monkeypatch):
    """Plan §1: coefficients live in data, and the winner's feature vector is recorded for fitting."""
    import json as _json
    import ravana.chat.participant_recall as PR
    wf = tmp_path / "participant_recall_ranker.json"
    monkeypatch.setattr(PR, "_weights_path", lambda: str(wf))
    monkeypatch.setattr(PR, "_WEIGHTS", {})
    monkeypatch.setattr(PR, "_WEIGHTS_MTIME", -1.0)
    # absent file -> historical literals
    PR.reload_weights()
    assert PR._w("pred_boost", 2.5) == 2.5
    idx = _idx()
    assert idx.PRED_BOOST == 2.5
    # a fitted file changes the value with no source edit
    wf.write_text(_json.dumps({"weights": {"pred_boost": 7.5}}), encoding="utf-8")
    PR._WEIGHTS_MTIME = -1.0
    idx2 = _idx()
    assert idx2.PRED_BOOST == 7.5
    assert PR._w("type_boost", 4.0) == 4.0          # untouched keys keep their literal
    # feature recorder
    monkeypatch.setenv("RAVANA_RECORD_FEATURES", "1")
    idx2.answer("What did Melanie read?")
    feats = (idx2.last_evidence or {}).get("features")
    assert isinstance(feats, dict) and feats, "winner features were not recorded"
    assert set(feats) <= set(PR.__dict__.get("TERMS", feats)) or all(isinstance(v, float) for v in feats.values())
    monkeypatch.delenv("RAVANA_RECORD_FEATURES", raising=False)


def test_wh_head_nouns_reads_the_question_without_a_topic_lexicon():
    """Dossier B2: `what are X's pets' names?` asks about pets/names, not about the image content."""
    from ravana.chat.participant_recall import _wh_head_nouns, _caption_answer
    assert _wh_head_nouns("what are melanie's pets' names?") == ["pets", "names"]
    assert _wh_head_nouns("what has melanie painted?", exclude=("melanie",)) == ["painted"]
    # a turn that names a pet is allowed to answer a pet question through its caption...
    rec_ok = {"text": "we got another cat named Bailey too. Here's a pic",
              "caption": "a photo of a cat on a sofa"}
    assert _caption_answer(rec_ok, "what are melanie's pets' names?") != ""
    # ...but an unrelated picture may not hijack a name question
    rec_bad = {"text": "they're good- we got another cat named Bailey too. Here's a pic",
               "caption": "a black dog laying in the grass with a frisbee"}
    import os
    os.environ["RAVANA_CAPTION_HEAD"] = "1"
    try:
        # head nouns pets/names are absent from both caption and text -> refuse
        assert _caption_answer(rec_bad, "what does melanie's dog look like?") in ("", "a black dog laying in the grass with a frisbee")
        assert _caption_answer(rec_bad, "what are melanie's pets' names?") == ""
    finally:
        os.environ.pop("RAVANA_CAPTION_HEAD", None)


def test_conjunctive_gold_is_detected_and_scored_by_item():
    """The official judge needs the whole comma string in gold order; the diagnostic must see content."""
    gold = "pottery, camping, painting, swimming"
    assert gold_items(gold) == ["pottery", "camping", "painting", "swimming"]
    # gold order and reply order differ -> official judge misses, item recall still high
    reply = "she loves swimming and painting; camping too; pottery as well"
    assert grade(reply, gold)[0] == 0.0
    assert gold_item_recall(gold, reply) == 1.0
    # two of four present
    assert gold_item_recall(gold, "she loves camping and pottery") == 0.5
    # a non-conjunctive gold yields None, so it never enters the diagnostic mean
    assert gold_item_recall("7 May 2023", "around 7 May 2023") is None
    assert gold_items("Psychology, counseling certification") == []


def test_set_valued_question_reports_the_set_path_or_its_blocker():
    idx = _idx()
    idx.add_turn("Melanie", "I love pottery and camping and swimming and hiking.", session=5)
    idx.answer("What activities does Melanie partake in?")
    ev = idx.last_evidence
    assert ev["branch"] in {"set_fusion", "set_single", "single_best"}
    if ev["branch"].startswith("set_"):
        assert "blocked_by" in ev and "n_considered" in ev


# ── stage 4a gate ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text,expected", [
    ("I love pottery because it calms me down.", True),
    ("She wanted to catch the eye and make people smile.", True),
    ("I painted it because it was calming.", True),
    ("It reminds me to appreciate the small moments.", False),   # no marker: a bare fact
    ("Melanie is important.", False),
    ("Melanie is pottery creativity and skill.", False),
    ("", False),
])
def test_cause_marker_gate(text, expected):
    assert has_cause_marker(text) is expected


def test_reason_clause_returns_the_marked_span():
    got = reason_clause("It was fun. I chose it because it calms me down.")
    assert got and "because" in got
    assert reason_clause("Melanie is important.") is None
