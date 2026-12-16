"""A page's heading is not an answer.

Measured: "what is basalt used for?" answered "Basalt is a dark-coloured volcanic
rock rich in magnesium and iron. Listed Below Are 7 Different Ways in Which Basalt
Can Be Used #1." — a heading and a list marker read out as if they were the answer.

The filter is structural (Title-Case dominance, list markers, page-navigation
words, a sentence without final punctuation) and stops at the first heading, so
prose before it survives. A multi-sentence definition must pass through untouched.
"""
import os
import sys

_PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_PROJ, "ravana", "src"))
sys.path.insert(0, os.path.join(_PROJ, "ravana_ml", "src"))

from ravana.chat.engine_web_search import WebSearchMixin  # noqa: E402


def test_heading_and_list_marker_are_dropped():
    src = ("Basalt is a dark-coloured volcanic rock rich in magnesium and iron. "
           "Listed Below Are 7 Different Ways in Which Basalt Can Be Used #1.")
    got = WebSearchMixin._drop_page_furniture(src)
    assert got.endswith("magnesium and iron."), got
    assert "Listed Below" not in got and "#1" not in got, got


def test_multi_sentence_prose_survives():
    src = ("A river is a stream of water. It flows downhill. "
           "It can flood after heavy rain.")
    assert WebSearchMixin._drop_page_furniture(src) == src


def test_navigation_phrase_is_dropped():
    got = WebSearchMixin._drop_page_furniture("Bees are insects. Read more about bees.")
    assert got == "Bees are insects.", got
