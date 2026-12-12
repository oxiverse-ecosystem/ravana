"""The seam: text -> propositions -> episodic -> (recurrence) -> semantic -> store.

The behaviour worth pinning is that reading a page ONCE does not create knowledge, and
that the store hand-off writes exactly the facts that were admitted.
"""
import sys
from pathlib import Path

import pytest

PROJ = Path(__file__).resolve().parents[2]
for p in (PROJ, PROJ / "ravana" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

try:
    import spacy
    spacy.load("en_core_web_sm")
    _HAVE_MODEL = True
except Exception:                       # pragma: no cover - CI has no spaCy model
    _HAVE_MODEL = False

from ravana.language.learning_pipeline import LearningPipeline  # noqa: E402
from ravana.language.learned_props import LearnedProps  # noqa: E402

PAGE = ("Zorbite is a naturally occurring volcanic glass. "
        "Zorbite is used for surgical scalpel blades.")


def test_add_row_writes_and_dedupes(tmp_path):
    store = LearnedProps(root=str(tmp_path))
    assert store.add_row("zorbite", "is_a", "volcanic glass", "http://x", 0.9)
    assert not store.add_row("zorbite", "is_a", "volcanic glass", "http://y", 0.9)
    assert store.count() == 1


def test_add_row_refuses_empty_slots(tmp_path):
    store = LearnedProps(root=str(tmp_path))
    assert not store.add_row("", "is_a", "glass")
    assert not store.add_row("zorbite", "", "glass")
    assert not store.add_row("zorbite", "is_a", "-")


@pytest.mark.skipif(not _HAVE_MODEL, reason="spaCy model not available")
def test_ingest_never_writes_semantic_memory():
    pipe = LearningPipeline()
    r = pipe.ingest_text(PAGE, "http://x")
    assert r["semantic_before_consolidation"] == 0
    assert len(pipe.memory.semantic) == 0


@pytest.mark.skipif(not _HAVE_MODEL, reason="spaCy model not available")
def test_recurrence_is_what_makes_a_fact_durable():
    pipe = LearningPipeline()
    pipe.ingest_text(PAGE, "http://x")
    first = pipe.consolidate(1)
    assert first["promoted"] == 0, "one exposure must not promote"
    pipe.ingest_text(PAGE, "http://y")      # the page recurs
    second = pipe.consolidate(1)
    assert second["promoted"] >= 1
    assert len(pipe.memory.semantic) >= 1


@pytest.mark.skipif(not _HAVE_MODEL, reason="spaCy model not available")
def test_promoted_rows_carry_their_audit_trail():
    pipe = LearningPipeline()
    pipe.ingest_text(PAGE, "http://x")
    pipe.consolidate(1)
    pipe.ingest_text(PAGE, "http://y")
    pipe.consolidate(1)
    rows = pipe.promoted_rows()
    assert rows
    row = rows[0]
    assert row["confidence"] > 0
    assert "http://" in row["provenance"]
    assert isinstance(row["features"], dict)
