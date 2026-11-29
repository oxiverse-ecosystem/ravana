"""Regression tests for the default-off RAVANA_HRR_BIND_CACHE optimization.

Evidence required here: flag OFF is byte-identical to the original bind path;
flag ON is byte-identical, copy-independent, and leaves graph+HRR state
unchanged in-process and after a cold pickle reload. No gate, threshold,
item, prompt or scoring rule is involved.
"""
import hashlib
import os
import pickle
import sys

import numpy as np
import pytest

_PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (os.path.join(_PROJ, "ravana_ml", "src"), os.path.join(_PROJ, "ravana", "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ravana.core.dual_code_space import DualCodeSpace  # noqa: E402
from ravana.core.hrr_reasoner import HRRReasoner  # noqa: E402
from ravana.core.vsa import hrr_bind  # noqa: E402
from ravana_ml.graph import ConceptGraph  # noqa: E402

FLAG = "RAVANA_HRR_BIND_CACHE"
WORDS = ["lion", "tiger", "bear", "wolf", "fox", "cat", "dog", "rain",
         "cloud", "storm", "heat", "ice", "water", "steam", "gale", "thaw"]


@pytest.fixture(scope="module")
def tiny_npz(tmp_path_factory):
    rng = np.random.RandomState(7)
    vecs = rng.randn(len(WORDS), 100).astype(np.float32)
    proj = (rng.randn(64, 100) / 10.0).astype(np.float32)
    path = tmp_path_factory.mktemp("glove") / "tiny.npz"
    np.savez(path, words=np.array(WORDS), vecs=vecs, proj=proj)
    return str(path)


def make_dual(npz_path, flag):
    """Construct with the flag set only during __init__, then restore env."""
    old = os.environ.get(FLAG)
    try:
        if flag is None:
            os.environ.pop(FLAG, None)
        else:
            os.environ[FLAG] = flag
        return DualCodeSpace(npz_path, hrr_dim=256, lift_seed=0, whiten=True,
                             sparse_k=0, unitary_roles=True)
    finally:
        if old is None:
            os.environ.pop(FLAG, None)
        else:
            os.environ[FLAG] = old


def test_default_off_unchanged(tiny_npz):
    for flag in (None, "0", "false"):
        dual = make_dual(tiny_npz, flag)
        assert dual._bind_cache_enabled is False
        assert dual._bind_cache == {}
        a = dual.bind_role("verb", "causes")
        b = dual.bind_role("verb", "causes")
        expected = hrr_bind(dual.role("verb"), dual.atom_hrr("causes"))
        assert np.array_equal(a, expected) and np.array_equal(b, expected)
        assert dual._bind_cache == {}  # no cache writes on the default path


def test_flag_on_byte_identical_and_copy_independent(tiny_npz):
    dual = make_dual(tiny_npz, "1")
    assert dual._bind_cache_enabled is True
    first = dual.bind_role("verb", "causes")
    second = dual.bind_role("verb", "causes")
    expected = hrr_bind(dual.role("verb"), dual.atom_hrr("causes"))
    assert np.array_equal(first, expected)
    assert np.array_equal(second, expected)
    assert first is not second
    template = dual._bind_cache[("verb", "causes")][2]
    assert first is not template and second is not template
    first[:] = 12345.0
    third = dual.bind_role("verb", "causes")
    assert np.array_equal(third, expected)  # mutation cannot poison the cache
    assert len(dual._bind_cache) == 1  # computed once for the unique pair


def test_encode_fact_parity_across_flags(tiny_npz):
    off = make_dual(tiny_npz, None)
    on = make_dual(tiny_npz, "1")
    triples = [(WORDS[i % len(WORDS)], ("is", "causes", "part_of")[i % 3],
                WORDS[(i * 5 + 3) % len(WORDS)]) for i in range(120)]
    for s, v, o in triples:
        assert np.array_equal(off.encode_fact(s, v, o), on.encode_fact(s, v, o))
    assert len(on._bind_cache) < 40  # repeated verbs/subjects are reused


def test_cache_invalidated_when_atom_replaced(tiny_npz):
    dual = make_dual(tiny_npz, "1")
    dual.bind_role("subject", "lion")
    new_atom = np.linspace(-0.5, 0.5, dual.hrr_dim).astype(np.float32)
    dual._lut_hrr["lion"] = new_atom
    got = dual.bind_role("subject", "lion")
    assert np.array_equal(got, hrr_bind(dual.role("subject"), new_atom))
    dual.clear_bind_cache()
    assert dual._bind_cache == {}


def _digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def state_digest(g, reasoner):
    h = hashlib.sha256()
    for nid in sorted(g.nodes):
        h.update(("N|%s|%s\n" % (nid, g.nodes[nid].label)).encode("utf-8"))
    for key in sorted(g.edges):
        e = g.edges[key]
        h.update(("E|%s|%s|%s|%s|%s|%s\n" % (
            key[0], key[1], e.weight, e.confidence, e.relation_type,
            e.edge_type)).encode("utf-8"))
        h.update(_digest(e.relation_vector).encode("ascii") + b"\n")
        h.update(repr(e.source_metadata).encode("utf-8") + b"\n")
    for key in sorted(reasoner._facts):
        h.update(("F|%s|%s|%s\n" % (key[0], key[1],
                  _digest(reasoner._facts[key]))).encode("ascii"))
    h.update(("A|%s\n" % "|".join(sorted(reasoner._atoms))).encode("utf-8"))
    for k in sorted(reasoner._by_subject):
        h.update(("S|%s|%s\n" % (k, "|".join(
            "%s:%s" % p for p in reasoner._by_subject[k]))).encode("utf-8"))
    for k in sorted(reasoner._by_verb):
        h.update(("V|%s|%s\n" % (k, "|".join(
            sorted(reasoner._by_verb[k])))).encode("utf-8"))
    return h.hexdigest()


def build_graph(dual):
    g = ConceptGraph()
    reasoner = HRRReasoner(dual)

    def hook(s, v, o):
        reasoner.encode(s.split("#", 1)[0], v, o.split("#", 1)[0])
    g._fact_encode_hook = hook
    nodes = [g.add_node(label="%s#c%d" % (w, i % 2)).id
             for i, w in enumerate(WORDS)]
    rels = ["is", "causes", "part_of", "enables"]
    for i in range(80):
        s, t = nodes[i % len(nodes)], nodes[(i * 5 + 3) % len(nodes)]
        if s != t:
            g.add_edge(s, t, relation_type=rels[i % len(rels)],
                       confidence=0.4 + (i % 5) * 0.01)
    return g, reasoner, hook


def test_graph_state_digest_and_cold_reload_parity(tiny_npz):
    b_g, b_r, b_hook = build_graph(make_dual(tiny_npz, None))
    c_g, c_r, c_hook = build_graph(make_dual(tiny_npz, "1"))
    b_digest = state_digest(b_g, b_r)
    assert b_digest == state_digest(c_g, c_r)

    b_g2 = pickle.loads(pickle.dumps(b_g))
    c_g2 = pickle.loads(pickle.dumps(c_g))
    b_g2._fact_encode_hook = b_hook
    c_g2._fact_encode_hook = c_hook
    assert state_digest(b_g2, b_r) == b_digest
    assert state_digest(c_g2, c_r) == b_digest
    for i in range(10):
        s, t = sorted((i % len(WORDS), (i * 3 + 5) % len(WORDS)))
        if s != t:
            b_g2.add_edge(s, t, relation_type="causes", confidence=0.77)
            c_g2.add_edge(s, t, relation_type="causes", confidence=0.77)
    assert state_digest(b_g2, b_r) == state_digest(c_g2, c_r)
