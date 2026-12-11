"""Which source to believe when two disagree — the smallest honest piece of it.

Bars:
  T1  a claim held by one clean domain outranks the same claim held only by a
      domain whose facts were previously retracted
  T2  a claim restated by three distinct domains outranks the same claim from one
  T3  a single-source fact still has a positive confidence (no spurious zeroing)

Truth discovery proper (Yin, Han & Yu 2007; Dong et al. 2015 Knowledge-Based Trust)
alternates fact confidence and source reliability. This is not that — it is one
iteration of the source half, which is what fits in a store of append-only JSONL.
"""
import json
import sys
from pathlib import Path

PROJ = Path(__file__).resolve().parents[2]
for p in (PROJ, PROJ / "ravana" / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from ravana.language.learned_props import LearnedProps  # noqa: E402


def _store(tmp_path):
    return LearnedProps(root=str(tmp_path))


def _add(st, subj, rel, target, source):
    """Write a row directly so the source URL is exact."""
    import os
    os.makedirs(os.path.dirname(st.path), exist_ok=True)
    st._keys.add((subj, rel, target.lower()))
    with open(st.path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"subject": subj, "relation": rel,
                             "target": target, "source": source}) + "\n")


def test_retracted_source_loses_authority(tmp_path):
    st = _store(tmp_path)
    # shady.example has a history: a fact of its own was withdrawn.
    _add(st, "basalt", "found_in", "the ocean", "https://shady.example/a")
    st.retract("basalt", "found_in", "the ocean", reason="wrong")
    st._keys.add(("basalt", "found_in", "the ocean"))  # the live claim returns
    _add(st, "basalt", "found_in", "the coast", "https://good.example/b")

    ranked = st.ranked_targets("basalt", "found_in")
    assert ranked[0][0] == "the coast", ranked
    assert ranked[0][1] > ranked[1][1], ranked


def test_three_domains_outrank_one(tmp_path):
    st = _store(tmp_path)
    for dom in ("https://a.example/x", "https://b.example/x", "https://c.example/x"):
        _add(st, "pumice", "formed_from", "lava", dom)
    _add(st, "pumice", "formed_from", "ash", "https://d.example/x")
    ranked = st.ranked_targets("pumice", "formed_from")
    assert ranked[0][0] == "lava", ranked
    assert ranked[0][1] > ranked[1][1], ranked


def test_single_source_is_not_zeroed(tmp_path):
    st = _store(tmp_path)
    _add(st, "obsidian", "has_property", "glassy", "https://one.example/p")
    ranked = st.ranked_targets("obsidian", "has_property")
    assert ranked and ranked[0][1] > 0, ranked


def test_domain_parsing_strips_scheme_and_www(tmp_path):
    st = _store(tmp_path)
    assert LearnedProps._domain("https://www.example.org/page") == "example.org"
    assert LearnedProps._domain("https://en.wikipedia.org/wiki/Obsidian") == "en.wikipedia.org"
    assert LearnedProps._domain("chat") == "chat"
