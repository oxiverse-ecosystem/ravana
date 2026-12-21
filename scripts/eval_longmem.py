#!/usr/bin/env python3
"""
LoCoMo + LongMemEval adapter harness for RAVANA.

These are external long-term-conversational-memory benchmarks. Both feed a
multi-session dialogue history, then ask a question whose answer must be
recalled from an earlier session. We:

  1. Feed each session's utterances into RAVANA process_turn IN ORDER
     (so the hippocampal/episodic buffer accumulates the history).
  2. Ask the benchmark question.
  3. Grade with a lenient RECALL metric: RAVANA is generative (not
     extractive), so we score a hit if the gold answer string (or its
     salient tokens) appears in RAVANA's response. We report both an
     exact-substring score and a token-overlap (F1-ish) score.

Gold data (downloaded via IntentForge search -> authors' releases):
  - data/benchmarks_external/locomo10.json          (snap-research/locomo)
  - data/benchmarks_external/longmemeval_oracle_50.jsonl (xiaowu0162/longmemeval-cleaned)

Usage:
  python scripts/eval_longmem.py --bench locomo   --limit 3
  python scripts/eval_longmem.py --bench longmem  --limit 20
  python scripts/eval_longmem.py --bench both     --limit 5
"""
import sys
import os
import re
import json
import time
import argparse

_proj_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _proj_root)
sys.path.insert(0, os.path.join(_proj_root, "ravana", "src"))
sys.path.insert(0, os.path.join(_proj_root, "ravana-v2"))
sys.path.insert(0, os.path.join(_proj_root, "ravana_ml", "src"))

os.environ["RAVANA_SILENT"] = "1"

_STOP = {
    "the", "a", "an", "of", "to", "in", "on", "at", "for", "and", "or",
    "is", "was", "were", "are", "be", "been", "with", "as", "by", "it",
    "that", "this", "she", "he", "they", "her", "his", "their", "i",
    "did", "do", "does", "had", "has", "have", "what", "when", "where",
    "who", "why", "how", "which",
}


def _norm(s):
    return re.sub(r"[^a-z0-9' ]", " ", str(s).lower()).strip()


def _tokens(s):
    return [w for w in _norm(s).split() if w and w not in _STOP and len(w) > 1]


def _gold_alternatives(gold):
    """Split LongMemEval multi-alternative gold answers such as
    '7 days. 8 days (including the last day) is also acceptable.'"""
    s = str(gold or "").strip()
    if not s:
        return []
    alts = [s]
    if "acceptable" in s.lower() or ";" in s or ". " in s:
        parts = re.split(r"[.;]\s*|\bis\s+also\s+acceptable\b", s, flags=re.I)
        for p in parts:
            p = re.sub(r"\([^)]*\)", "", p).strip(" .,;:")
            if p and len(p) >= 3 and not re.match(r"^(?:is|also|acceptable|or)$", p, re.I):
                alts.append(p)
    return alts


def gold_items(gold):
    """Split a conjunctive (comma/'and') gold into items; [] when it is not one.

    A LoCoMo set answer is a CONJUNCTION (`pottery, camping, painting, swimming`), not a list of
    alternatives, and `_gold_alternatives` intentionally does not split on commas — so the official
    exact-substring judge can only ever score a reply that reproduces the whole string in gold order.
    Measured on conv-0: 17 golds are ≥3-item conjunctions, 0 of them currently hit, and only 3 have
    gold order equal to the order the items are mentioned. That makes the official metric blind to
    whether set retrieval improved; this function feeds a DIAGNOSTIC (§6), never the headline.
    """
    s = str(gold or "").strip()
    if not s:
        return []
    parts = [p.strip(" .;") for p in re.split(r",\s*|\s+and\s+", s)]
    parts = [p for p in parts if len(p) >= 2]
    return parts if len(parts) >= 3 else []


def gold_item_recall(gold, response):
    """Fraction of a conjunctive gold's items present in the reply. None when gold is not conjunctive.

    Substring match on normalised text, with the item's own words required in order. It is a diagnostic
    of CONTENT coverage and is deliberately not part of `exact`/`f1`.
    """
    items = gold_items(gold)
    if not items:
        return None
    r = _norm(response)
    hit = 0
    for it in items:
        n = _norm(it)
        if not n:
            continue
        if n in r or _norm_ctl(it) in _norm_ctl(response):
            hit += 1
            continue
        toks = n.split()
        if toks and all(t in r for t in toks):
            hit += 1
    return hit / len(items)


def grade(response, gold, mode: str = "lenient"):
    """Return (exact_hit, token_f1). Lenient recall grading with multi-alt gold support.

    ``mode`` selects the containment rule (docs/PLAN_LOCOMO_GAP.md §6):
      lenient    — gold OR any `;`/`. `-split alternative is a substring (default,
                   the historical headline; it can score a wrong-content reply when
                   an alternative is as short as "Yes").
      strict     — the FULL gold string must appear (capability number).
      normalized — a CONTROL arm: person names and pronouns collapse to a single
                   placeholder and articles are dropped, so `She got hurt` matches
                   `Melanie got hurt`. Report it beside the others; never bank its
                   delta as capability.
    """
    r = _norm(response)
    g = _norm(gold)
    if not g:
        return 0.0, 0.0
    if mode == "strict":
        exact = 1.0 if g in r else 0.0
    elif mode == "normalized":
        exact = 1.0 if _norm_ctl(gold) in _norm_ctl(response) else 0.0
    else:
        exact = 1.0 if any(_norm(a) and _norm(a) in r for a in _gold_alternatives(gold)) else 0.0
    gt = set(_tokens(gold))
    rt = set(_tokens(response))
    if not gt:
        return exact, exact
    overlap = len(gt & rt)
    recall = overlap / len(gt)
    prec = overlap / len(rt) if rt else 0.0
    f1 = (2 * prec * recall / (prec + recall)) if (prec + recall) else 0.0
    return exact, f1


_PERSON_RE = re.compile(r"\b(?:caroline|melanie)\b", re.I)
_PRONOUN_RE = re.compile(r"\b(?:she|he|they|her|his|their|them|him|hers|theirs)\b", re.I)
_ARTICLE_RE = re.compile(r"\b(?:a|an|the)\b", re.I)


def _norm_ctl(text) -> str:
    """Control-arm normaliser: names and pronouns -> one placeholder, no articles.

    Deterministic, applied identically to gold and reply. It exists so the
    pronoun/name substitution the engine performs (first person -> third) is not
    scored as a wrong answer; it is a grader control, not a capability claim.
    """
    t = _PERSON_RE.sub(" _p ", str(text))
    t = _PRONOUN_RE.sub(" _p ", t)
    t = _ARTICLE_RE.sub(" ", t)
    return re.sub(r"\s+", " ", _norm(t)).strip()


def grade_all(response, gold) -> dict:
    """All three judge modes, for side-by-side reporting and per-case recording."""
    out = {}
    for mode in ("strict", "lenient", "normalized"):
        ex, f1 = grade(response, gold, mode=mode)
        out[f"exact_{mode}"] = ex
        out[f"f1_{mode}"] = round(f1, 4)
    return out


def make_engine(suffix):
    from scripts.ravana_chat import CognitiveChatEngine
    # Isolate engine persistence (weights DB / dialogue memory) with the
    # benchmark's temp data dir. Without an explicit data_dir the engine writes
    # <repo>/weights/ravana_weights{suffix}.db, so repeated runs with the same
    # suffix reuse a previous run's dialogue-memory rows.
    data_dir = os.environ.get("RAVANA_DATA_DIR")
    if not data_dir:
        import tempfile
        data_dir = tempfile.mkdtemp(prefix="ravana_eval_")
        os.environ["RAVANA_DATA_DIR"] = data_dir
    e = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                            user_suffix=suffix, data_dir=data_dir)
    try:
        e.stop_background_learning()
    except Exception:
        pass
    return e


def feed_and_ask(engine, utterances, question):
    """Feed all history utterances, then ask the question."""
    for u in utterances:
        if not u:
            continue
        try:
            if isinstance(u, tuple) and len(u) == 2:
                role, txt = u
                if role == "assistant" and hasattr(engine, "record_assistant_turn"):
                    engine.record_assistant_turn(txt)
                else:
                    engine.process_turn(txt)
            else:
                engine.process_turn(u)
        except Exception:
            pass
    try:
        return engine.process_turn(question) or ""
    except Exception as e:
        return f"<error: {e}>"


def run_locomo(path, limit, max_q=None, trace=None):
    data = json.load(open(path, encoding="utf-8"))
    results = []
    for si, sample in enumerate(data[:limit]):
        conv = sample["conversation"]
        # Collect utterances across sessions in order. LoCoMo provides each
        # session's real-world date in `session_N_date_time`; that timestamp is
        # part of the INPUT the model is meant to use to answer temporal
        # questions ("when did X happen"), so we prepend it as a context turn
        # before each session's utterances (not doing so makes every cat-2
        # date question unanswerable).
        utter = []
        n = 1
        while f"session_{n}" in conv:
            dt = conv.get(f"session_{n}_date_time", "")
            if dt:
                utter.append(f"(Session {n}, dated {dt})")
            for turn in conv[f"session_{n}"]:
                spk = turn.get("speaker", "")
                txt = turn.get("text", "")
                cap = (turn.get("blip_caption") or "").strip()
                if txt:
                    # LoCoMo is multimodal: `blip_caption` is the textual
                    # surrogate of the shared image, part of the situation
                    # model for that turn (Zwaan & Radvansky 1998).  The
                    # engine strips the marker before other routers parse
                    # the turn and attaches it to episodic recall.
                    if cap:
                        utter.append(f"{spk}: [image: {cap}] {txt}")
                    else:
                        utter.append(f"{spk}: {txt}")
            n += 1
        # Build memory ONCE per dialogue, then ask all questions against it
        # (this is how LoCoMo is scored: one accumulated history, many Qs).
        engine = make_engine(f"_locomo_{si}")
        for u in utter:
            try:
                engine.process_turn(u)
            except Exception:
                pass
        qa_list = sample["qa"]
        if max_q:
            qa_list = qa_list[:max_q]
        for qa in qa_list:
            q = qa.get("question")
            gold = qa.get("answer")
            if gold is None or q is None:
                continue  # some adversarial cat-5 have no answer
            try:
                engine._last_recall = None      # fresh evidence per case
                resp = engine.process_turn(q) or ""
            except Exception as e:
                resp = f"<error: {e}>"
            ex, f1 = grade(resp, gold)
            _jm = grade_all(resp, gold)
            _ir = gold_item_recall(gold, resp)
            results.append({"cat": qa.get("category"), "exact": ex,
                            "f1": f1, "q": q, "gold": gold,
                            "resp": resp[:120], "item_recall": _ir, **_jm})
            if trace is not None:
                trace.add_case(
                    case_id=f"conv{si}_q{len(results)}",
                    category=qa.get("category"), question=q, gold=gold,
                    response=resp, exact=ex, f1=f1,
                    strategy=str(getattr(engine, "_last_strategy", "") or ""),
                    extra={"sessions": max(0, n - 1),
                           "turns_ingested": len(utter),
                           # STAGE-0 (docs/PLAN_LOCOMO_GAP.md §5): the gold
                           # evidence ids this row is answerable from, and the
                           # route's own record of what it used. Without these
                           # a miss cannot be attributed to retrieval,
                           # composition or the grader.
                           "gold_evidence": qa.get("evidence") or [],
                           "item_recall": _ir,
                           "recall": getattr(engine, "_last_recall", None),
                           **_jm})
    return results


def run_longmem(path, limit, trace=None):
    results = []
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    for i, ex in enumerate(rows[:limit]):
        q = ex.get("question")
        gold = ex.get("answer")
        utter = []
        dates = ex.get("haystack_dates", [])
        raw_harness = os.environ.get("RAVANA_LME_RAW_HARNESS", "0") == "1"
        for si, sess in enumerate(ex.get("haystack_sessions", []), 1):
            if not raw_harness and si - 1 < len(dates) and dates[si - 1]:
                utter.append(("user", f"(Session {si}, dated {dates[si - 1]})"))
            for turn in sess:
                role = turn.get("role", "")
                content = turn.get("content", "")
                if content:
                    utter.append(f"{role}: {content}" if raw_harness else (role, content))
        engine = make_engine(f"_lme_{i}")
        engine._last_recall = None          # fresh evidence per case
        resp = feed_and_ask(engine, utter, q)
        e_, f1 = grade(resp, gold)
        results.append({"type": ex.get("question_type"), "exact": e_,
                        "f1": f1, "q": q, "gold": gold, "resp": resp[:120]})
        if trace is not None:
            trace.add_case(
                case_id=ex.get("question_id") or f"lme_{i}",
                category=ex.get("question_type"), question=q, gold=gold,
                response=resp, exact=e_, f1=f1,
                strategy=str(getattr(engine, "_last_strategy", "") or ""),
                extra={"sessions": len(ex.get("haystack_sessions") or []),
                       "turns_ingested": len(utter),
                       "recall": getattr(engine, "_last_recall", None)})
    return results


def summarize(name, results):
    if not results:
        print(f"{name}: no results")
        return
    n = len(results)
    ex = sum(r["exact"] for r in results) / n
    f1 = sum(r["f1"] for r in results) / n
    print(f"\n{'='*66}")
    print(f"  {name}: {n} questions")
    print(f"  Exact-substring recall : {ex:.3f}   (lenient, historical headline)")
    # The three judges side by side (docs/PLAN_LOCOMO_GAP.md §6). Only `strict`
    # is a capability number; `normalized` is a grader CONTROL for the engine's
    # first-person -> third-person re-centring.
    for _m in ("strict", "lenient", "normalized"):
        _k = f"exact_{_m}"
        if results and _k in results[0]:
            print(f"  judge {_m:11s}     : {sum(r[_k] for r in results) / n:.3f}")
    print(f"  Token-overlap F1       : {f1:.3f}")
    # DIAGNOSTIC, not part of the score: content coverage on conjunctive set golds. The official
    # judge requires the whole comma string in gold order, so it cannot see whether set retrieval
    # improved at all (see gold_items()). Never quote this as the benchmark number.
    _ir = [r["item_recall"] for r in results if r.get("item_recall") is not None]
    if _ir:
        print(f"  [diag] set-item recall   : {sum(_ir) / len(_ir):.3f}  (n={len(_ir)} conjunctive golds)")
    # per-category
    from collections import defaultdict
    byc = defaultdict(list)
    key = "cat" if "cat" in results[0] else "type"
    for r in results:
        byc[r.get(key)].append(r)
    print(f"  By {key}:")
    for c, rs in sorted(byc.items(), key=lambda x: str(x[0])):
        cf1 = sum(x["f1"] for x in rs) / len(rs)
        cex = sum(x["exact"] for x in rs) / len(rs)
        print(f"    {str(c):22s} n={len(rs):3d}  exact={cex:.3f}  f1={cf1:.3f}")
    print(f"{'='*66}")
    # a few examples
    print("  Examples:")
    for r in results[:4]:
        print(f"    Q: {r['q'][:60]}")
        print(f"      gold: {str(r['gold'])[:50]}  | resp: {r['resp'][:60]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", choices=["locomo", "longmem", "both"],
                    default="both")
    ap.add_argument("--limit", type=int, default=3)
    ap.add_argument("--max_q", type=int, default=0,
                    help="cap questions per LoCoMo dialogue (0=all)")
    ap.add_argument("--out", default="")
    ap.add_argument("--no-trace", action="store_true",
                    help="skip writing reports/traces/<run>/ per-case evidence")
    args = ap.parse_args()

    base = os.path.join(_proj_root, "data", "benchmarks_external")
    allres = {}
    t0 = time.time()
    from scripts.bench_trace import RunTrace
    cfg = {"limit": args.limit, "max_q": args.max_q}
    if args.bench in ("locomo", "both"):
        p = os.path.join(base, "locomo10.json")
        print(f"Running LoCoMo (limit={args.limit} dialogues)...")
        tr = None if args.no_trace else RunTrace("locomo", config=cfg)
        r = run_locomo(p, args.limit, max_q=(args.max_q or None), trace=tr)
        if tr is not None:
            s = tr.close()
            print(f"trace -> {s['dir']}  shapes={s['shapes']}")
        summarize("LoCoMo", r)
        allres["locomo"] = r
    if args.bench in ("longmem", "both"):
        p = os.path.join(base, "longmemeval_oracle_50.jsonl")
        print(f"Running LongMemEval (limit={args.limit} questions)...")
        tr = None if args.no_trace else RunTrace("longmem", config=cfg)
        r = run_longmem(p, args.limit, trace=tr)
        if tr is not None:
            s = tr.close()
            print(f"trace -> {s['dir']}  shapes={s['shapes']}")
        summarize("LongMemEval", r)
        allres["longmem"] = r
    print(f"\nTotal time: {time.time()-t0:.1f}s")
    if args.out:
        json.dump(allres, open(args.out, "w"), indent=2)
        print(f"Saved raw results -> {args.out}")


if __name__ == "__main__":
    main()
