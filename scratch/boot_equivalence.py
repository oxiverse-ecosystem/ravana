#!/usr/bin/env python3
"""SCRATCH: brief GloVe-present boot equivalence, OFF vs ON flag.

Each arm boots its OWN copy of the worktree store (no shared data_dir), with
the same prompts, RAVANA_PRIOR_ACT_TRACE=1 and RAVANA_GLOVE_BOOT_MEMO=1.
No save() call; no gate/threshold/item/prompt change.
"""
import hashlib
import json
import os
import sys

WT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(WT, "ravana_ml", "src"),
                os.path.join(WT, "ravana", "src")]
os.environ["RAVANA_OFFLINE"] = "1"
os.environ["RAVANA_PRIOR_ACT_TRACE"] = "1"
os.environ["RAVANA_GLOVE_BOOT_MEMO"] = "1"

from ravana.chat.engine import CognitiveChatEngine  # noqa: E402

PROMPTS = ["lion is a cat.", "what is a lion?", "heat causes steam.",
           "what causes steam?"]


def digest(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def state_parts(eng):
    g, r = eng.graph, eng.hrr_reasoner
    hn, he, hf = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
    edge_fields = {}
    for nid in sorted(g.nodes):
        hn.update(("N|%s|%s\n" % (nid, g.nodes[nid].label)).encode("utf-8"))
    for key in sorted(g.edges):
        e = g.edges[key]
        md = dict(e.source_metadata)
        md.pop("ingested_at", None)  # wall-clock stamp, not graph state
        md.pop("timestamp", None)
        fields = [str(e.weight), str(e.confidence), e.relation_type,
                  e.edge_type, digest(e.relation_vector),
                  json.dumps(md, sort_keys=True, default=str)]
        edge_fields["%s-%s" % key] = fields
        he.update(("E|%s|%s|%s|%s|%s|%s\n" % tuple([key[0], key[1]] + fields[:4])
                   ).encode("utf-8"))
        he.update(fields[4].encode("ascii") + b"\n")
        he.update(fields[5].encode("utf-8") + b"\n")
    if r is not None:
        for key in sorted(r._facts):
            hf.update(("F|%s|%s|%s\n" % (
                key[0], key[1], digest(r._facts[key]))).encode("ascii"))
        hf.update(("A|%s\n" % "|".join(sorted(r._atoms))).encode("utf-8"))
    parts = {"nodes": hn.hexdigest(), "edges": he.hexdigest(),
             "facts": hf.hexdigest(), "edge_fields": edge_fields}
    h = hashlib.sha256()
    for k in ("nodes", "edges", "facts"):
        h.update(parts[k].encode("ascii") + b"\n")
    parts["digest"] = h.hexdigest()
    return parts


def run(flag, arm):
    data_dir = os.path.join(WT, "scratch", "boot_eq", arm, "weights")
    assert os.path.exists(os.path.join(data_dir, "ravana_weights.pkl")), data_dir
    if flag is None:
        os.environ.pop("RAVANA_HRR_BIND_CACHE", None)
    else:
        os.environ["RAVANA_HRR_BIND_CACHE"] = flag
    eng = CognitiveChatEngine(data_dir=data_dir, user_suffix="")
    cache = getattr(eng.dual_code, "_bind_cache", None)
    print("ARM=%s FLAG=%s DUAL=%s CACHE_ENABLED=%s" % (
        arm, flag, bool(eng.dual_code),
        getattr(eng.dual_code, "_bind_cache_enabled", None)), flush=True)
    replies = []
    for p in PROMPTS:
        replies.append(str(eng.process_turn(p)))
    parts = state_parts(eng)
    edge_fields = parts.pop("edge_fields")
    out = {
        "arm": arm,
        "flag": flag,
        "replies": replies,
        "parts": parts,
        "digest": parts["digest"],
        "hrr_facts": len(eng.hrr_reasoner) if eng.hrr_reasoner else 0,
        "edges": len(eng.graph.edges),
        "bind_cache_entries": len(cache) if cache is not None else 0,
        "_edge_fields": edge_fields,
    }
    printed = {k: v for k, v in out.items() if k != "_edge_fields"}
    print("ARM_RESULT=" + json.dumps(printed, sort_keys=True), flush=True)
    return out


def main():
    off = run(None, "off")
    off2 = run(None, "off2")   # repeated-baseline control on its OWN store copy
    on = run("1", "on")
    for name, a, b in (("OFF_VS_OFF2", off, off2), ("OFF_VS_ON", off, on)):
        print("%s_PARTS=%s" % (name, json.dumps({
            k: (a["parts"][k] == b["parts"][k])
            for k in ("nodes", "edges", "facts", "digest")},
            sort_keys=True)), flush=True)
        fa, fb = a["_edge_fields"], b["_edge_fields"]
        diffs = [(k, i, fa[k][i], fb[k][i])
                 for k in sorted(set(fa) & set(fb))
                 for i in range(6) if fa[k][i] != fb[k][i]]
        print("%s_EDGE_DIFFS=%d FIRST=%s" % (
            name, len(diffs), json.dumps(diffs[:3])), flush=True)
    eq = (off["replies"] == on["replies"] and off["digest"] == on["digest"]
          and off["hrr_facts"] == on["hrr_facts"]
          and off["edges"] == on["edges"])
    control = off["digest"] == off2["digest"] and off["replies"] == off2["replies"]
    print("BASELINE_CONTROL_PASS=%s" % control, flush=True)
    print("BOOT_REPLIES_EQUAL=%s" % (off["replies"] == on["replies"]), flush=True)
    print("BOOT_DIGEST_OFF=%s" % off["digest"], flush=True)
    print("BOOT_DIGEST_ON=%s" % on["digest"], flush=True)
    print("BOOT_EQUIVALENCE=%s" % ("PASS" if eq and control else "FAIL"), flush=True)


if __name__ == "__main__":
    main()
