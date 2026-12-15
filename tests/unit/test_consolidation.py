"""Consolidation: one taxonomy built by replay over every store.

The defects this addresses all had the same shape -- the writer wrote store A and
the reader read store B ("definition invisible to the composer", "is_a invisible
to animacy", "chat cannot assert a category at all").

Theory: complementary learning systems, fast episodic -> slow structural
consolidation through interleaved replay (McClelland, McNaughton & O'Reilly,
1995, Psychological Review 102(3):419-457); replay in sleep (Wilson &
McNaughton, 1994, Science 265:676-679; Diekelmann & Born, 2010, Nature Reviews
Neuroscience 11:114-126); synaptic homeostasis -- what survives down-scaling is
what was reinforced (Tononi & Cirelli, 2006, Sleep Medicine Reviews 10(1):49-62);
schema-consistent facts need one exposure (Tse et al., 2007, Science 316:76-82).
"""
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_ROOT, "ravana", "src"))

from ravana.language.consolidation import Consolidator, parents_of  # noqa: E402


def _write_props(root, rows, name="props_learned.jsonl"):
    os.makedirs(os.path.join(root, "data"), exist_ok=True)
    path = os.path.join(root, "data", name)
    with open(path, "w", encoding="utf-8") as fh:
        for subj, rel, tgt, src in rows:
            fh.write(json.dumps({"subject": subj, "relation": rel,
                                 "target": tgt, "source": src,
                                 "evidence": f"{subj} {rel} {tgt}"}) + "\n")
    # the store's root detection looks for props.jsonl
    with open(os.path.join(root, "data", "props.jsonl"), "a", encoding="utf-8"):
        pass


def test_duplicates_coalesce_with_support(tmp_path):
    root = str(tmp_path)
    _write_props(root, [
        ("zorblat", "is_a", "bird", "chat"),
        ("zorblat", "is_a", "bird", "web"),
        ("zorblat", "is_a", "bird", "corpus"),
    ])
    view = Consolidator(root=root).build()
    assert view["parents"]["zorblat"]["bird"] == 3


def test_transitive_closure_reaches_the_grandparent(tmp_path):
    """Two corroborated links: zorblat -> bird -> animal."""
    root = str(tmp_path)
    _write_props(root, [
        ("zorblat", "is_a", "bird", "chat"),
        ("zorblat", "is_a", "bird", "web"),
        ("bird", "is_a", "animal", "chat"),
        ("bird", "is_a", "animal", "web"),
    ])
    view = Consolidator(root=root).build()
    parents = parents_of(view, "zorblat")
    assert "bird" in parents
    assert "animal" in parents, view["parents"].get("zorblat")


def test_one_off_edges_do_not_inherit(tmp_path):
    """A single capture must not propagate: that is the down-scaling signal."""
    root = str(tmp_path)
    _write_props(root, [
        ("zorblat", "is_a", "bird", "chat"),          # single source
        ("bird", "is_a", "animal", "chat"),
        ("bird", "is_a", "animal", "web"),
    ])
    view = Consolidator(root=root).build()
    assert "animal" not in parents_of(view, "zorblat")


def test_conflicting_senses_are_kept_not_resolved(tmp_path):
    root = str(tmp_path)
    _write_props(root, [
        ("bank", "is_a", "institution", "chat"),
        ("bank", "is_a", "institution", "web"),
        ("bank", "is_a", "river", "chat"),
    ])
    view = Consolidator(root=root).build()
    parents = view["parents"]["bank"]
    assert "institution" in parents and "river" in parents


def test_pronouns_and_clauses_are_not_parents(tmp_path):
    root = str(tmp_path)
    _write_props(root, [
        ("zorblat", "is_a", "it", "chat"),
        ("zorblat", "is_a", "changing", "chat"),
        ("zorblat", "is_a", "its own small blue device", "chat"),
        ("zorblat", "is_a", "bird", "chat"),
    ])
    view = Consolidator(root=root).build()
    assert set(view["parents"]["zorblat"]) == {"bird"}


def test_classifier_construction_keeps_the_head(tmp_path):
    """"a zorblat is a kind of bird" must store `bird`, not `kind`."""
    root = str(tmp_path)
    _write_props(root, [("zorblat", "is_a", "kind of bird", "chat")])
    view = Consolidator(root=root).build()
    assert "bird" in view["parents"]["zorblat"]


def test_graph_edges_enter_only_through_taxonomic_relations(tmp_path):
    class _Node:
        def __init__(self, nid, label):
            self.id, self.label = nid, label

    class _Edge:
        def __init__(self, relation_type):
            self.relation_type = relation_type

    class _Graph:
        def __init__(self):
            self.nodes = {1: _Node(1, "zorblat"), 2: _Node(2, "bird"),
                          3: _Node(3, "sun")}
            self._out = {1: [(2, _Edge("is_a")), (3, _Edge("colour"))]}

        def get_outgoing(self, nid):
            return self._out.get(nid, [])

        def get_node(self, nid):
            return self.nodes.get(nid)

    root = str(tmp_path)
    _write_props(root, [])
    view = Consolidator(root=root).build(graph=_Graph())
    assert "bird" in view["parents"]["zorblat"]
    assert "sun" not in view["parents"]["zorblat"]


def test_dry_run_writes_nothing(tmp_path):
    root = str(tmp_path)
    _write_props(root, [("zorblat", "is_a", "bird", "chat")])
    c = Consolidator(root=root)
    c.run(write=False)
    assert not os.path.exists(c.out_path)
    c.run(write=True)
    assert os.path.exists(c.out_path)
    assert Consolidator.load_view(root) is not None
