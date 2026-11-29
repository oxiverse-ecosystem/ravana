#!/usr/bin/env python3
"""SCRATCH (boot-free): byte-identical caching of repeated HRR role bindings.

Arms:
  BASE  = unmodified production DualCodeSpace / HRRReasoner / ConceptGraph
  CAND  = local monkeypatch of DualCodeSpace.bind_role only (NO production edit)

Checks:
  1. exact array equality of encode_fact on repeated/unique (s, v, o)
  2. graph+HRR state digest equality after 2,000 add_edge hook writes
  3. cold-reload (pickle) parity, then continued-write parity
  4. copy independence: mutating a returned binding cannot poison the cache
  5. wall-clock speedup at the profiled 6,419-edge load
No engine boot, no store write, no gate/threshold/item/scoring change.
"""
import hashlib
import json
import os
import pickle
import sys
import time

WT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WT, "ravana_ml", "src"))
sys.path.insert(0, os.path.join(WT, "ravana", "src"))

import numpy as np  # noqa: E402
from ravana.core.dual_code_space import DualCodeSpace  # noqa: E402
from ravana.core.hrr_reasoner import HRRReasoner  # noqa: E402
from ravana.core.vsa import hrr_bind  # noqa: E402
from ravana_ml.graph import ConceptGraph  # noqa: E402

NPZ = os.path.join(WT, "weights", "ravana_glove_cache.npz")
assert os.path.exists(NPZ), NPZ
ORIG_BIND = DualCodeSpace.bind_role


def cached_bind(self, role, filler_word):
    """Candidate: compute each (role, word) binding once, copy per caller."""
    d = getattr(self, "_scratch_bind_cache", None)
    if d is None:
        d = self._scratch_bind_cache = {}
    r = self.role(role)
    a = self.atom_hrr(filler_word)
    key = (role, str(filler_word).lower())
    hit = d.get(key)
    if hit is not None and hit[0] is r and hit[1] is a:
        return hit[2].copy()
    v = hrr_bind(r, a)
    d[key] = (r, a, v)
    return v.copy()


def enable_candidate():
    DualCodeSpace.bind_role = cached_bind


def disable_candidate():
    DualCodeSpace.bind_role = ORIG_BIND


def arr_digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def state_digest(g, reasoner):
    h = hashlib.sha256()
    for nid in sorted(g.nodes):
        h.update(("N|%s|%s\n" % (nid, g.nodes[nid].label)).encode("utf-8"))
    for (s, t) in sorted(g.edges):
        e = g.edges[(s, t)]
        h.update(("E|%s|%s|%s|%s|%s|%s|%s\n" % (
            s, t, e.weight, e.confidence, e.relation_type, e.edge_type,
            e.shortcut)).encode("utf-8"))
        h.update(arr_digest(e.relation_vector).encode("ascii") + b"\n")
        h.update(json.dumps(e.source_metadata, sort_keys=True,
                            default=str).encode("utf-8") + b"\n")
    for key in sorted(reasoner._facts):
        h.update(("F|%s|%s|%s\n" % (
            key[0], key[1], arr_digest(reasoner._facts[key]))).encode("ascii"))
    h.update(("A|%s\n" % "|".join(sorted(reasoner._atoms))).encode("utf-8"))
    for k in sorted(reasoner._by_subject):
        h.update(("S|%s|%s\n" % (k, "|".join(
            "%s:%s" % p for p in reasoner._by_subject[k]))).encode("utf-8"))
    for k in sorted(reasoner._by_verb):
        h.update(("V|%s|%s\n" % (k, "|".join(
            sorted(reasoner._by_verb[k])))).encode("utf-8"))
    return h.hexdigest()


def fresh_dual():
    return DualCodeSpace(NPZ, hrr_dim=4096, lift_seed=0, whiten=True,
                         sparse_k=256, unitary_roles=True)


def vocab():
    keys = [w for w in list(fresh_dual()._lut64.keys())[:70]]
    assert len(keys) >= 60, len(keys)
    return keys


def make_hook(r):
    def hook(s, v, o):
        r.encode(s.split("#", 1)[0], v, o.split("#", 1)[0])
    return hook


def build_graph(dual, words, n_edges=2000):
    g = ConceptGraph()
    r = HRRReasoner(dual)
    # Mirror the production _hrr_encode_hook: strip the '#...' graph-identity
    # suffix so HRR atoms are the bare GloVe words (no hash-seeded OOV atoms).
    g._fact_encode_hook = make_hook(r)
    nodes = []
    for i in range(60):
        nodes.append(g.add_node(label="%s#c%d" % (words[i % len(words)], i % 3)).id)
    rels = ["is", "causes", "part_of", "enables", "similar_to", "precedes",
            "located_in", "resembles"]
    for i in range(n_edges):
        s = nodes[i % len(nodes)]
        t = nodes[(i * 7 + 3) % len(nodes)]
        if s == t:
            continue
        g.add_edge(s, t, relation_type=rels[i % len(rels)],
                   confidence=0.5 + (i % 7) * 0.01, weight=0.4)
    return g, r


def main():
    t_start = time.perf_counter()
    words = vocab()
    print("VOCAB=%d NPZ=%s" % (len(words), os.path.basename(NPZ)), flush=True)

    # --- fresh, independently constructed instances (same deterministic lift)
    disable_candidate()
    b_dual = fresh_dual()
    enable_candidate()
    c_dual = fresh_dual()
    disable_candidate()

    triples = [(words[i % 60] + "#c%d" % (i % 3),
                ("is", "causes", "part_of", "enables")[i % 4],
                words[(i * 7 + 3) % 60] + "#c%d" % ((i + 1) % 3))
               for i in range(300)]
    # warm-up before timing / comparison
    for s, v, o in triples[:10]:
        b_dual.encode_fact(s, v, o)
    enable_candidate()
    for s, v, o in triples[:10]:
        c_dual.encode_fact(s, v, o)
    disable_candidate()

    base_arrays = [b_dual.encode_fact(s, v, o) for s, v, o in triples]
    enable_candidate()
    cand_arrays = [c_dual.encode_fact(s, v, o) for s, v, o in triples]
    exact = all(np.array_equal(a, b) for a, b in zip(base_arrays, cand_arrays))
    print("DIRECT_ARRAY_EQUAL=%s N=%d" % (exact, len(triples)), flush=True)
    assert exact, "encode_fact arrays differ"

    # copy independence: mutate a returned binding, then re-read from cache
    b_bind = b_dual.bind_role("verb", "causes")
    c_bind = c_dual.bind_role("verb", "causes")
    assert np.array_equal(b_bind, c_bind)
    c_bind[:] = 12345.0
    c_after = c_dual.bind_role("verb", "causes")
    assert np.array_equal(b_dual.bind_role("verb", "causes"), c_after)
    assert not np.array_equal(c_after, np.full_like(c_after, 12345.0))
    assert c_after is not c_dual._scratch_bind_cache[("verb", "causes")][2]
    print("COPY_INDEPENDENCE=PASS", flush=True)

    # --- graph + HRR state digest, in-process
    disable_candidate()
    b_g, b_r = build_graph(b_dual, words)
    b_digest = state_digest(b_g, b_r)
    enable_candidate()
    c_g, c_r = build_graph(c_dual, words)
    c_digest = state_digest(c_g, c_r)
    disable_candidate()
    print("GRAPH_COUNTS_BASE=%d nodes %d edges" % (len(b_g.nodes), len(b_g.edges)), flush=True)
    print("GRAPH_DIGEST_BASE=%s" % b_digest, flush=True)
    print("GRAPH_DIGEST_CAND=%s" % c_digest, flush=True)
    print("GRAPH_DIGEST_EQUAL=%s" % (b_digest == c_digest), flush=True)
    assert b_digest == c_digest, "graph/HRR state digests differ"

    # --- cold-reload parity + continued writes
    b_g2 = pickle.loads(pickle.dumps(b_g))
    c_g2 = pickle.loads(pickle.dumps(c_g))
    b_g2._fact_encode_hook = make_hook(b_r)
    c_g2._fact_encode_hook = make_hook(c_r)
    assert state_digest(b_g2, b_r) == b_digest
    assert state_digest(c_g2, c_r) == c_digest
    for i in range(12):
        s, t = sorted((i % 60, (i * 3 + 5) % 60))
        if s == t:
            continue
        b_g2.add_edge(s, t, relation_type="causes", confidence=0.77)
        c_g2.add_edge(s, t, relation_type="causes", confidence=0.77)
    b_post = state_digest(b_g2, b_r)
    c_post = state_digest(c_g2, c_r)
    print("COLD_RELOAD_PRE_EQUAL=%s POST_EQUAL=%s" % (
        b_digest == c_digest, b_post == c_post), flush=True)
    assert b_post == c_post, "cold-reload continued-write digests differ"

    # --- timing at the profiled edge load (6,419 hook writes)
    n = 6419
    bench = [(words[i % 60], ("is", "causes", "part_of", "enables")[i % 4],
              words[(i * 7 + 3) % 60]) for i in range(n)]
    bench_dual = fresh_dual()
    for label, use_cand in (("BASE", False), ("CAND", True),
                            ("BASE2", False), ("CAND2", True)):
        if use_cand:
            enable_candidate()
        else:
            disable_candidate()
        t0 = time.perf_counter()
        for s, v, o in bench:
            bench_dual.encode_fact(s, v, o)
        dt = time.perf_counter() - t0
        print("BENCH_%s_SECS=%.3f" % (label, dt), flush=True)
        if label == "BASE":
            t_base = dt
        if label == "CAND":
            t_cand = dt
    print("SPEEDUP=%.2fx" % (t_base / t_cand), flush=True)
    print("SCRATCH_VERDICT=%s" % ("PASS" if exact and b_digest == c_digest
                                  and b_post == c_post else "FAIL"), flush=True)
    print("SCRATCH_ELAPSED=%.1fs" % (time.perf_counter() - t_start), flush=True)


if __name__ == "__main__":
    main()
