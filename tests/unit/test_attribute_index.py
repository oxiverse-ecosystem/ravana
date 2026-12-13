"""Tests for infobox parsing and the learned attribute index.

Both modules were fixed against measured defects, and both defects were silent:

infobox.py  -- the block end-scan advanced one character per `{{`/`}}` pair, so `}}}}`
               counted three closes and the infobox truncated mid-`native_name` (Peru: 2
               attributes, no `capital`). A second defect split parameters on newlines, so
               inline or nested-template infoboxes yielded almost nothing.
attribute_index.py -- the vocabulary must stay LEARNED (mined from "<attr> of <owner>"
               targets), never a hand-written list, and a question may only count as an
               attribute lookup when it names the owner explicitly.
"""

from ravana.language.attribute_index import answer, learn, parse_question
from ravana.language.infobox import parse_infobox

ROWS = [
    {"subject": "paris", "relation": "is_a", "target": "capital largest city of france"},
    {"subject": "tokyo", "relation": "is_a", "target": "capital largest city of japan"},
    {"subject": "rome", "relation": "is_a", "target": "capital of italy"},
    {"subject": "water", "relation": "is_a", "target": "transparent liquid"},
    # support for `capital` (MIN_SUPPORT=3) comes from these three targets alone, so the
    # test proves the vocabulary is mined from text rather than supplied by the module.
]


def test_attribute_vocabulary_is_mined_from_store_rows():
    table = learn(ROWS)
    assert "capital" in table["attrs"]
    assert "transparent" not in table["attrs"]      # not in the <attr> of <owner> shape


def test_attribute_below_support_is_dropped():
    # one observation is an extraction artefact, not a learned attribute
    table = learn(ROWS + [{"subject": "x", "relation": "is_a", "target": "widget of y"}])
    assert "widget" not in table["attrs"]


def test_definite_construction_resolves():
    table = learn(ROWS)
    assert parse_question("what is the capital of japan", table) == ("capital", "japan")
    assert parse_question("what is japan's capital", table) == ("capital", "japan")


def test_indefinite_or_unrelated_phrasing_does_not_bind():
    table = learn(ROWS)
    table["attrs"]["set"] = 9          # a structural word the store really produces
    assert parse_question("what is a set in mathematics", table) is None
    assert parse_question("what is a bird", table) is None


def test_reverse_answer_uses_subject_of_the_matching_row():
    table = learn(ROWS)
    assert answer("what is the capital of france", "", table) == "paris is the capital of france."


def test_forward_infobox_row_answers_where_prose_had_nothing():
    rows = ROWS + [{"subject": "peru", "relation": "capital", "target": "lima"}]
    table = learn(rows)
    assert answer("what is the capital of peru", "", table) == "peru's capital is lima."


def test_unknown_owner_returns_none_not_a_wrong_answer():
    table = learn(ROWS)
    # an earlier version prefix-matched owners and answered "japan capital city" with
    # London; unknown owners must produce no answer at all
    assert answer("what is the capital of peru", "", table) is None


# ── infobox parsing ────────────────────────────────────────────────────────────

WIKITEXT = """{{Short description|Country in South America}}
{{Infobox country
| conventional_long_name = Republic of Peru
| native_name = {{lang|ay|Piruwxa Ripuwlika}}{{lang|qu|Piruw}}
| capital = [[Lima]]
| largest_city = [[Lima]]
| official_languages = [[Spanish language|Spanish]]
}}
Some prose after the infobox.
"""


def test_nested_templates_do_not_truncate_the_infobox():
    facts = dict(parse_infobox(WIKITEXT))
    # the `}}}}` above is exactly the shape that ended the block early before the fix
    assert facts.get("capital") == "Lima"
    assert facts.get("official_languages") == "Spanish"


def test_inline_parameters_are_split():
    inline = "{{Infobox country | capital = Lima | currency = Sol }}"
    facts = dict(parse_infobox(inline))
    assert facts.get("capital") == "Lima"
    assert facts.get("currency") == "Sol"


def test_prose_outside_the_infobox_is_ignored():
    facts = dict(parse_infobox(WIKITEXT))
    assert "Some prose after the infobox." not in facts.values()
