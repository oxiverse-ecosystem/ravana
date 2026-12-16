"""Provenance depth: a definition's PAGE TITLE decides whether it is about the key.

Measured defect: the store holds `global` -> "a cross-functional team that helps
Cornell thrive worldwide" — a sentence about *Global Cornell* kept under a common
adjective and recited as the definition of "global".

Pre-flight against the live API showed the discrimination that works:

    Global         -> page title "Global"       (same head  -> keep)
    Global_Cornell -> "Global Cornell"          (different  -> refuse)
    Bees           -> "Bee" redirect            (stem match -> keep)

So the title's HEAD is compared with the concept's head, stem-insensitive. An
"mentions a proper noun" heuristic was rejected in the pre-flight because it
false-positives on "the Sun" inside the definition of *light*.

The round-trip is pinned FIRST: a provenance field that disappears on reload is the
`__getstate__` failure mode this codebase has already paid for once.
"""
import os
import sys
import tempfile

import pytest

_PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_PROJ, "ravana", "src"))
sys.path.insert(0, os.path.join(_PROJ, "ravana_ml", "src"))

from ravana.language.definition_store import DefinitionStore  # noqa: E402

_CORNELL = "a cross-functional team that helps Cornell thrive worldwide"


def _store(root):
    return DefinitionStore(str(root))


# ── the store ────────────────────────────────────────────────────────────────
def test_title_survives_a_reload(tmp_path):
    st = _store(tmp_path)
    st.add("river", "a natural stream of water", source="web", title="River")
    st2 = _store(tmp_path)                       # fresh instance, same files
    cands = st2.alternatives("river")
    assert cands, "the row did not survive a reload"
    assert cands[0].get("title") == "River", cands[0]


def test_a_title_head_mismatch_is_not_selected(tmp_path):
    st = _store(tmp_path)
    st.add("global", _CORNELL, source="web", title="Global Cornell | Cornell")
    assert st.best("global") is None, (
        "a definition whose page is about a different entity was served as the "
        "definition of the key")


def test_a_plural_key_matches_its_singular_title(tmp_path):
    st = _store(tmp_path)
    st.add("bees", "insects of the tribe Apini", source="web", title="Bee")
    assert st.best("bees") == "insects of the tribe Apini"


def test_a_matching_title_is_unaffected(tmp_path):
    st = _store(tmp_path)
    st.add("speed of light", "the speed of light in vacuum is constant",
           source="web", title="Speed of light")
    assert st.best("speed of light")


def test_no_title_means_no_opinion(tmp_path):
    """Rows that predate the field must keep working (fail-open)."""
    st = _store(tmp_path)
    st.add("gravity", "a fundamental force", source="web")
    assert st.best("gravity") == "a fundamental force"


# ── the producer: the writer actually supplies it ────────────────────────────
@pytest.fixture(scope="module")
def eng():
    from ravana.chat.engine import CognitiveChatEngine
    d = tempfile.mkdtemp(prefix="ravana_title_")
    return CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                               data_dir=d, user_suffix="_title")


def test_the_writer_carries_the_last_fetched_title(eng):
    """The producer end: a definition written after a fetch inherits that page's
    title, and the store refuses the mismatched one.

    Uses a fresh key: the shared store already holds a `global` row from boot, and
    a repeat only reinforces it (see the backfill test for that case)."""
    eng._last_article_title = "Global Cornell | Cornell University"
    eng._write_definition("globalthing", _CORNELL, source="web",
                          evidence="globalthing is a team")
    assert eng._definition_store.best("globalthing") is None


def test_the_writer_stores_a_matching_title(eng):
    eng._last_article_title = "River"
    eng._write_definition("river", "a natural stream of fresh water", source="web",
                          evidence="a river is a natural stream of fresh water")
    assert eng._definition_store.best("river")

def test_a_repeated_sighting_backfills_a_missing_title(tmp_path):
    """Rows written before the field existed must be repairable, or a shared store
    can never gain provenance: re-learning the identical sentence only reinforces."""
    st = _store(tmp_path)
    st.add("global", _CORNELL, source="web")                     # legacy row
    assert st.best("global") == _CORNELL
    st.add("global", _CORNELL, source="web", title="Global Cornell")
    assert st.best("global") is None, "backfill did not reach the selection rule"
    st2 = _store(tmp_path)
    assert st2.alternatives("global") == [], "backfill did not survive a reload"
