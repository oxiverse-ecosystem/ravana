"""Tests for event-grounded reconstructive recall mechanisms.

Covers mechanisms in docs/RESEARCH_RECONSTRUCTIVE_EPISODIC_RECALL.md:
- owner resolution with multiple named speakers (source monitoring)
- polar verification (Yes/No from self-attribution, denial from other speaker)
- event-time anchoring by explicit session date
- multimodal caption binding (demonstrative object and depicted text)
- cross-speaker recommendation title binding
- compound token normalization
"""
from ravana.chat.participant_recall import (
    ParticipantRecall,
    _caption_content,
    _compound_tokens,
)


def _ctx(pr, owner="melanie", n=30):
    fillers = [
        "The garden grew quiet beside the river at dusk.",
        "A yellow kite drifted above the old wooden bridge.",
        "Winter snow covered the northern hills before dawn.",
        "Fresh bread cooled on the kitchen windowsill.",
        "The copper kettle whistled softly near the stove.",
    ]
    for k in range(n):
        pr.add_turn(owner, f"{fillers[k % len(fillers)]} Marker {k}.",
                    session=1, date="1 May, 2020")


def test_multi_speaker_question_resolves_asker_as_owner():
    pr = ParticipantRecall()
    _ctx(pr)
    pr.add_turn("caroline", 'I loved "Becoming Nicole" - highly recommend it.',
                session=7)
    pr.add_turn("melanie", "Been reading that book you recommended a while ago.",
                session=7)
    ans = pr.answer("What book did Melanie read from Caroline's suggestion?")
    assert ans and "Becoming Nicole" in ans


def test_polar_verification_self_and_other_source_monitoring():
    pr = ParticipantRecall()
    _ctx(pr)
    pr.add_turn("caroline", "The garden grew quiet beside the river at dusk.", session=2)
    pr.add_turn("melanie", "Yeah, I made this bowl in my class. It was fun shaping the clay by hand.", session=5)
    assert pr.answer("Did Melanie make the bowl?") == "Yes"
    # The same action is denied for the other speaker: source monitoring.
    assert pr.answer("Did Caroline make the bowl?") == "No"


def test_event_time_anchor_prefers_october_session():
    pr = ParticipantRecall()
    _ctx(pr)
    pr.add_turn("melanie", "I attended a pottery fair in the park.",
                session=2, date="8 May, 2022")
    pr.add_turn("melanie", "I attended a pottery fair in the town hall.",
                session=17, date="13 October, 2023")
    ans = pr.answer("What pottery fair did Melanie attend in October 2023?")
    assert ans and "town hall" in ans


def test_caption_demonstrative_returns_depicted_object():
    pr = ParticipantRecall()
    _ctx(pr)
    pr.add_turn(
        "melanie", "The kids loved it! They made this!",
        session=8, caption="a photo of a cup with a dog face on it")
    ans = pr.answer("What kind of pottery did Melanie and her kids make?")
    assert ans and "cup" in ans.lower()


def test_caption_depicted_text_answers_what_it_says():
    pr = ParticipantRecall()
    _ctx(pr)
    pr.add_turn(
        "caroline", "I made a sign for the march.",
        session=17, caption="a photography of a sign that says trans lives matter")
    ans = pr.answer("What do the posters Caroline made at the poetry event say?")
    assert ans and "trans lives matter" in ans.lower()


def test_caption_content_strips_generic_frame_only():
    assert _caption_content("a photo of a cup with a dog face on it") \
        == "a cup with a dog face on it"
    assert _caption_content("") == ""


def test_compound_token_normalization_binds_road_trip():
    toks = _compound_tokens("their road trip was scary".split())
    assert "roadtrip" in toks
