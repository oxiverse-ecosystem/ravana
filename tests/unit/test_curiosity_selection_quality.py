"""What the curiosity drive chooses to learn.

A 5-minute measured burst (before these gates) tried 149 topics and produced
ZERO rows: the candidate set was dominated by scraped page chrome and foreign
tokens ("sources", "archived", "google", "site", "guides", "zijn", "het"), with
"philosophy" re-selected every cycle. A drive that spends its budget on web
boilerplate learns nothing while looking busy, so the CHOICE is the mechanism.

Two rules are pinned here:
  * a candidate must be a NAMED gap -- an English word the embedding model knows,
    with existing structure to attach to (no bare labels, no foreign tokens);
  * a topic that has produced nothing twice is not tried a third time
    (falsification memory), instead of re-researching "rain" every cycle.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))
sys.path.insert(0, os.path.join(_ROOT, "ravana-v2", "src"))
sys.path.insert(0, os.path.join(_ROOT, "ravana_ml", "src"))

BOILERPLATE = {"sources", "archived", "google", "site", "guides", "access",
               "zijn", "het", "wiktionary", "website", "months"}


def _engine(suffix):
    from ravana.chat.engine import CognitiveChatEngine
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                              user_suffix=suffix)
    eng._curiosity_drive_enabled = True
    eng._bg_learning_active = True
    eng.process_turn("hello")
    return eng


def test_selection_excludes_page_chrome_and_foreign_tokens():
    eng = _engine("_selq1")
    topics = set()
    for _ in range(3):
        topics |= set(eng._auto_select_curiosity_topics(4))
    assert topics, "selection returned nothing at all"
    leaked = topics & BOILERPLATE
    assert not leaked, leaked


def test_a_barren_topic_is_not_researched_again():
    eng = _engine("_selq2")
    eng._barren_topics = {"rain": 2}
    topics = set()
    for _ in range(3):
        topics |= set(eng._auto_select_curiosity_topics(4))
    assert "rain" not in topics
