"""Unit tests for brain-grounded memory & reasoning mechanisms (2026-12-19).

Covers:
1. ParticipantRecall: Porter stemming (move/moved), non-circular identity &
   activity member sets, and multi-facet MMR fusion.
2. Mental-model working-memory MCQ evaluation (LogiQA & TimeDial).
3. Reconstructive temporal delta & ordering (event_date vs session_date).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ravana" / "src"))

from ravana.chat.participant_recall import ParticipantRecall, stem
from ravana.core.fact_reasoning import mental_model_choice


def test_participant_recall_stem_and_identity():
    assert stem("moved") == stem("move")
    pr = ParticipantRecall()
    pr.add_turn("Caroline", "I'm a transgender woman and I moved from Sweden 4 years ago.")
    pr.add_turn("Caroline", "Painting helps me explore my identity and be true to myself.")
    ans = pr.answer("What is Caroline's identity?")
    assert ans is not None and "transgender woman" in ans.lower()
    ans_loc = pr.answer("Where did Caroline move from 4 years ago?")
    assert ans_loc is not None and "sweden" in ans_loc.lower()


def test_participant_recall_multi_facet_activity_fusion():
    pr = ParticipantRecall()
    pr.add_turn("Melanie", "Love the red and blue.")
    pr.add_turn("Melanie", "I enjoy pottery and camping on weekends.")
    pr.add_turn("Melanie", "I also love painting and swimming.")
    ans = pr.answer("What activities does Melanie partake in?")
    assert ans is not None
    low = ans.lower()
    assert "pottery" in low and "painting" in low


def test_mental_model_timedial_bounds_and_collocation():
    q1 = (
        "A: We'll be taking everything offline in about two hours' time. "
        "It'll be down for a minimum of twelve hours.\n"
        "B: That's fine. We've allowed ________ to be on the safe side.\n\n"
        "What word or phrase goes in the blank? "
        "Options: two hours; forty-eight hours; 12 days"
    )
    assert mental_model_choice(q1) == "forty-eight hours"

    q2 = (
        "B: most of the shops are closed at 22 or even earlier, but the internet "
        "operates ________ a day, seven days a week.\n\n"
        "What word or phrase goes in the blank? "
        "Options: 22 hours; seven seconds; 24 hours"
    )
    assert mental_model_choice(q2) == "24 hours"


def test_mental_model_logiqa_letter_prefix_and_polarity():
    q = (
        "Context: The prohibition of advertising cigarettes on public media does not "
        "reduce the number of young people smoking, because they have known for a long "
        "time that there are cigarettes in the world and know where to get them. "
        "They do not need advertisements to provide this information.\n\n"
        "Question: The following, if true, can weaken the above argument most?\n\n"
        "Options:\n"
        "A. Watching or listening to advertisements can increase a person's desire to obtain such products.\n"
        "B. Prohibition of cigarette advertisements on public media will cause other forms of cigarette advertisements to proliferate.\n"
        "C. Cigarette advertising on public media is a major expense for tobacco companies.\n"
        "D. Anti-smokers have advertised in the public media against smoking from the beginning.\n\n"
        "Which is the correct answer? Respond with the letter."
    )
    ans = mental_model_choice(q)
    assert ans is not None and ans[0] in "ABCD"


def test_mental_model_contrapositive_and_bijection():
    q_cond = (
        "Context: If Xiao Zhao goes to travel, then Xiao Qian, Xiao Sun and Xiao Li will go together.\n\n"
        "Question: If the above conclusion is true, then the following is also true?\n\n"
        "Options:\n"
        "A. If Xiao Zhao did not travel, at least one of Xiao Qian, Xiao Sun, and Xiao Li did not go.\n"
        "B. If Xiao Zhao did not travel, then Xiao Qian, Xiao Sun, and Xiao Li did not go.\n"
        "C. If Xiao Qian, Xiao Sun, and Xiao Li all travel, then Xiao Zhao also goes.\n"
        "D. If Xiao Sun didn't go to travel, then Xiao Zhao and Xiao Li wouldn't go.\n\n"
        "Which is the correct answer? Respond with the letter."
    )
    ans_c = mental_model_choice(q_cond)
    assert ans_c is not None and ans_c.startswith("D.")

    q_bij = (
        "Context: Zhao Ming, Qian Hong and Sun Jie were admitted to Peking University, "
        "Tsinghua University and Beijing Normal University. Classmate A guessed? Zhao Ming "
        "was admitted to Tsinghua University and Sun Jie was admitted to Beijing Normal University."
        "Student B guess? Zhao Ming was admitted to Beijing Normal University, Qian Hong was "
        "admitted to Tsinghua University.Student C guess? Zhao Ming was admitted to Peking "
        "University, Sun Jie was admitted to Tsinghua University.As a result, the students' "
        "guesses were half correct.\n\nQuestion: Well, their admission status is\n\nOptions:\n"
        "A. Zhao Ming, Qian Hong and Sun Jie were accepted by Peking University, Tsinghua University and Beijing Normal University respectively.\n"
        "B. Zhao Ming, Qian Hong and Sun Jie were admitted to Tsinghua University, Beijing Normal University and Peking University respectively.\n"
        "C. Zhao Ming, Qian Hong and Sun Jie were admitted to Beijing Normal University, Tsinghua University and Peking University respectively.\n"
        "D. Zhao Ming, Qian Hong and Sun Jie were accepted by Peking University, Beijing Normal University and Tsinghua University respectively.\n\n"
        "Which is the correct answer? Respond with the letter."
    )
    ans_b = mental_model_choice(q_bij)
    assert ans_b is not None and ans_b.startswith("A.")


def test_participant_recall_centering_discourse_anaphora():
    pr = ParticipantRecall()
    pr.add_turn("Melanie", "Caroline, I love your necklace! What does it mean to you?")
    pr.add_turn("Caroline", "It symbolizes love, faith, and strength.")
    ans = pr.answer("What does Caroline's necklace symbolize?")
    assert ans is not None and "love, faith, and strength" in ans.lower()


import pytest
from ravana.chat.participant_recall import ParticipantRecall, _HAS_WN


@pytest.mark.skipif(not _HAS_WN, reason="WordNet corpus unavailable")
def test_participant_recall_alias_wn_spread_and_unnamed_fallback():
    pr = ParticipantRecall()
    pr.add_turn("Melanie", "I took my kids to a pottery workshop and we made pots.")
    pr.add_turn("Caroline", "That charity race raised awareness for mental health.")
    pr.add_turn("Caroline", "Sunflowers mean warmth and happiness.")
    # Prefix alias: Mel -> Melanie
    a1 = pr.answer("What did Mel and her kids make during the pottery workshop?")
    assert a1 is not None and "pots" in a1.lower()
    # WordNet spreading: represent -> mean
    a2 = pr.answer("What do sunflowers represent according to Caroline?")
    assert a2 is not None and "warmth and happiness" in a2.lower()
    # Unnamed episodic fallback
    a3 = pr.answer("What did the charity race raise awareness for?")
    assert a3 is not None and "mental health" in a3.lower()
    # World knowledge still fails closed
    assert pr.answer("What is the capital of France?") is None


def test_participant_recall_constructive_simulation():
    pr = ParticipantRecall()
    pr.add_turn("Melanie", "I love camping in the mountains and exploring nature.")
    pr.add_turn("Caroline", "Gonna continue my edu and check out career options!")
    a_or = pr.simulate_hypothetical("Would Melanie be more interested in going to a national park or a theme park?")
    assert a_or is not None and "national park" in a_or.lower()
    a_no = pr.simulate_hypothetical("Would Caroline pursue writing as a career option?")
    assert a_no is not None and a_no.lower().startswith("likely no")
