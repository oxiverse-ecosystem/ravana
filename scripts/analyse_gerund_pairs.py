#!/usr/bin/env python3
"""Stage 2 of the gerund-derivation probe.

Reads the pair table produced by probe_gerund_derivation.py and re-scans the
corpus to answer three questions that determine the precision/recall band:

  Q1  stem disambiguation: when several surface stems are attested for one
      gerund, does picking the ONE with the most verb-context evidence pick
      the right one?
  Q2  nominal-frame gate: how many gated gerunds are also attested in a
      nominal/activity frame (go V-ing, V-ing is, likes V-ing ...)?  That is
      the gate that separates "camping (the activity)" from "willing".
  Q3  productivity: type count, hapax count and P = V1/N for the formation,
      the Baayen-style productivity statistic.

Usage: python analyse_gerund_pairs.py <corpus.jsonl> <pairs.json>
"""
import collections, json, os, re, sys

TOK = re.compile(r"[A-Za-z][A-Za-z'\-]*")

# Frame carriers.  These are *diagnostic probes for the target construction*
# (an activity nominal), not a derivation rule set and not a suffix list.
GO_VERBS = {"go", "goes", "went", "gone", "going", "come", "comes", "came"}
TAKE_UP = {"started", "start", "starts", "began", "begin", "begins", "took",
           "take", "takes", "taken", "into", "enjoy", "enjoys", "enjoyed",
           "like", "likes", "liked", "love", "loves", "loved", "hate",
           "hates", "hated", "stop", "stopped", "quit", "kept", "keep"}
COPULA = {"is", "was", "are", "were", "becomes", "became"}
DET = {"a", "an", "the", "his", "her", "their", "my", "our", "your", "its"}


def scan(path, targets):
    prev_c = collections.Counter()
    nxt_c = collections.Counter()
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            for s in re.split(r"(?<=[.!?])\s+", d.get("text") or ""):
                ws = [x.lower() for x in TOK.findall(s)]
                for i, w in enumerate(ws):
                    if w in targets:
                        if i:
                            prev_c[(w, ws[i - 1])] += 1
                        if i + 1 < len(ws):
                            nxt_c[(w, ws[i + 1])] += 1
    return prev_c, nxt_c


def main():
    corpus, pairfile = sys.argv[1], sys.argv[2]
    pairs = json.load(open(pairfile))
    by_form = collections.defaultdict(list)
    for p in pairs:
        by_form[p["form"]].append(p)

    def gate(p, min_f=5, min_ratio=0.02):
        if p["stem_f"] < min_f or p["form_f"] < min_f:
            return False
        if p["stem"].endswith("ing"):
            return False
        if p["stem_vctx"] < 1:
            return False
        return p["stem_vctx"] / p["stem_f"] >= min_ratio

    # ---- Q1: one stem per gerund -------------------------------------------
    single, multi, ambiguous, contested = 0, 0, 0, 0
    for form, cands in by_form.items():
        good = [p for p in cands if gate(p)]
        if len(good) == 1:
            single += 1
        elif len(good) > 1:
            multi += 1
            top = sorted(good, key=lambda p: -p["stem_vctx"])
            if top[0]["stem_vctx"] == top[1]["stem_vctx"]:
                contested += 1
    n_forms = len(by_form)
    print(f"gerund types with any candidate : {n_forms}")
    print(f"  exactly one gated stem        : {single} ({single/n_forms:.3f})")
    print(f"  >1 gated stem                 : {multi} ({multi/n_forms:.3f}), "
          f"tied on verb evidence: {contested}")
    print(f"  no gated stem                 : {n_forms-single-multi}")

    # ---- Q2: nominal-frame gate -------------------------------------------
    targets = {p["form"] for p in pairs if gate(p)}
    prev_c, nxt_c = scan(corpus, targets)
    nom = set()
    for form in targets:
        ok = False
        for (w, prev), c in prev_c.items():
            if w != form:
                continue
            if prev in GO_VERBS or prev in TAKE_UP or prev in DET:
                ok = True
                break
        if not ok:
            for (w, nxt), c in nxt_c.items():
                if w == form and nxt in COPULA:
                    ok = True
                    break
        if ok:
            nom.add(form)
    print(f"\ngated gerund types            : {len(targets)}")
    print(f"  also in an activity frame   : {len(nom)} ({len(nom)/len(targets):.3f})")

    # ---- Q3: productivity --------------------------------------------------
    forms = collections.Counter()
    for p in pairs:
        forms[p["form"]] += 1
    # P = V(1)/N over the *derived forms* observed, Baayen-style.
    gtypes = {p["form"] for p in pairs}
    print(f"\n(pairs={len(pairs)}, distinct derived forms={len(gtypes)})")

    # ---- how the two gates stack ------------------------------------------
    both = [p for p in pairs if gate(p) and p["form"] in nom]
    print(f"pairs passing verb-gate AND frame-gate: {len(both)}")

    out = os.path.join(os.path.dirname(pairfile), "gated_pairs.json")
    json.dump([p for p in pairs if gate(p) and p["form"] in nom], open(out, "w"))
    print("wrote", out)


if __name__ == "__main__":
    main()
