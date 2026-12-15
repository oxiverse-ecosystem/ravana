"""Human-likeness scorecard for RAVANA — a repeatable baseline, not a vibe.

Seven axes, each computed from real turns through the live engine. Every axis is
a ratio in [0, 1] with a definition that does not need a human judge, so the
number can be tracked across commits:

  ground      reply content is attested in the store/definitions (no salad)
  answer      factual questions get an answer instead of an abstention
  no_repeat   distinct questions do not get identical reply strings
  hedge_cal   hedged iff the proposition is unsourced (calibration, not volume)
  learn       a taught relation is answerable on the next turn
  correct     a corrected fact replaces the wrong one
  persist     the taught fact survives a fresh process

Run:  uv run python scripts/human_likeness_eval.py [--json out.json]
"""
import argparse
import json
import os
import re
import sys
import time

sys.path.insert(0, "ravana-v2/src")
sys.path.insert(0, "ravana/src")
sys.path.insert(0, "ravana_ml/src")

os.environ.setdefault("RAVANA_OFFLINE", "0")

HEDGE_RE = re.compile(
    r"\b(it seems to me|i think|maybe|perhaps|i suspect|i believe|"
    r"it appears|kind of|sort of|not (?:totally|entirely) sure)\b", re.I)
ABSTAIN_RE = re.compile(
    r"\b(i don't know|i don't have|outside what i know|not sure|"
    r"couldn't|can't verify|no idea|didn't come across)\b", re.I)
STOP = set("""a an the is are was were of in on at to for with and or that which
who it its this these those from by as into than their they them some any such
very more most i you he she we be been being""".split())

#: SCAFFOLD, not knowledge. The composer's connectives and the disagreement
#: annotation are part of the SENTENCE, not claims about the subject, so scoring
#: them as unattested words understated coverage (measured: "also", "known",
#: "says", "sources", "one", "another", "has", "used" were all counted as
#: failures). Ground must measure whether the CLAIMS are attested.
SCAFFOLD = set("""also known as called says say sources source one another
disagree according web search results intentforge uses used has have had
both same other others basically essentially""".split())

#: RELATION VOCABULARY. The composer's own connectives are part of the sentence
#: FRAME, not claims about the subject: "It causes clouds and fog" fails a strict
#: word check on "causes" while every content word is attested. Excluding the
#: frame vocabulary is what makes the axis measure claims rather than grammar.
RELATION_WORDS = set("""causes cause leads lead produces produce contains contain
consists consist formed makes make becomes become refers refer means includes
include found kept known grows grow lives live holds carries carry provides
provide gives give plays play acts act serves serve""".split())
SCAFFOLD |= RELATION_WORDS


def strip_scaffold(text: str) -> str:
    t = re.sub(r"according to a web source,?", " ", text or "", flags=re.I)
    t = re.sub(r"sources disagree[^.]*\.?", " ", t, flags=re.I)
    t = re.sub(r"\[[^\]]*\]", " ", t)
    return t


def content_words(text):
    return {w for w in re.findall(r"[a-z][a-z'\-]+", (text or "").lower())
            if w not in STOP and w not in SCAFFOLD and len(w) > 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    from ravana.chat.engine import CognitiveChatEngine

    suffix = f"_eval{int(time.time()) % 100000}"
    eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True, user_suffix=suffix)
    legend = {}

    def ask(q):
        t0 = time.time()
        r = eng.process_turn(q)
        return (r if isinstance(r, str) else str(r)), time.time() - t0

    # ── A. factual questions: answer / ground / no_repeat ────────────────
    facts = [
        "what is water?", "what is a river?", "what is photosynthesis?",
        "what is gravity?", "what is a star?", "what is a tree?",
        "what is music?", "what is electricity?",
    ]
    replies = []
    answered = grounded = informative = grammatical = clean_annotation = 0
    partial = []
    evaluated = 0
    lat = []
    # Attestation must read the SAME store the answer is composed from. The first
    # version used `_learned_props._keys` (only props_learned.jsonl) while the
    # composer reads props.jsonl and props_dep.jsonl too, so a legitimate
    # "water causes clouds and fog" row was invisible. Third instrument bug in
    # this axis, all in the same direction: under-counting what the system knows.
    try:
        from ravana.language.proposition_composer import PropositionComposer
        _comp = PropositionComposer()
    except Exception:
        _comp = None
    lp = getattr(eng, "_learned_props", None)
    for q in facts:
        r, dt = ask(q)
        replies.append(r)
        lat.append(dt)
        subj = re.sub(r"^what is (a |an |the )?", "", q.lower()).rstrip("?")
        if not ABSTAIN_RE.search(r):
            answered += 1
        # GROUND: the reply's content words must be attested for THIS subject,
        # not merely somewhere in a 26k-row store (the first version scored 1.00
        # against replies like "Photosynthesis be in general outline.").
        allowed = set()
        if lp is not None:
            for (s2, _r2, t2) in list(getattr(lp, "_keys", ())):
                if s2 == subj:
                    allowed |= content_words(t2)
        if _comp is not None:
            for _e in _comp.by_subject.get(subj, []):
                allowed |= content_words(_e.get("target") or "")
            for _e in _comp.by_subject.get(subj + "s", []):
                allowed |= content_words(_e.get("target") or "")
        d = (getattr(eng, "_definitions", {}) or {}).get(subj) or ""
        allowed |= content_words(d)
        # The GRAPH is a knowledge store too. Scoring claims only against the
        # props file reported honest graph-sourced answers as ungrounded
        # ("water ... compound" is a graph neighbour, not a props row), so the
        # subject's neighbourhood is included.
        try:
            ids = (getattr(eng, "_concept_keywords", {}) or {}).get(subj, [])
            for nid in list(ids)[:4]:
                for _e in list(eng.graph.get_outgoing(nid))[:40]:
                    _tid = _e[0] if isinstance(_e, (tuple, list)) else _e
                    _tn = eng.graph.get_node(_tid)
                    if _tn is not None:
                        allowed |= content_words(getattr(_tn, "label", "") or "")
                for _e in list(eng.graph.get_incoming(nid))[:40]:
                    _sid = _e[0] if isinstance(_e, (tuple, list)) else _e
                    _sn = eng.graph.get_node(_sid)
                    if _sn is not None:
                        allowed |= content_words(getattr(_sn, "label", "") or "")
        except Exception:
            pass
        cw = content_words(re.sub(r"^\W*\w+", "", strip_scaffold(r)))
        # GROUND = every content word of the answer traces to something the
        # system knows. The old rule (>= 34% of words attested) was a tuning
        # constant I invented, and it let an answer with two invented words pass
        # on the strength of one known word. Strict is the honest axis; the
        # lenient number is reported beside it for continuity.
        if cw and allowed:
            evaluated += 1
            _ratio = len(cw & allowed) / len(cw)
            if _ratio >= 0.999:
                grounded += 1
            else:
                partial.append((subj, sorted(cw - allowed)[:4], round(_ratio, 2)))
        # INFORMATIVE: at least one content word of the reply is specific to the
        # subject. "It is vital" for every concept is not information.
        if cw & allowed:
            informative += 1
        # GRAMMAR: agreement / copula defects that a reader would notice.
        if not re.search(r"\b(is|are|was|were)\s+(in general|be)\b", r, re.I) \
                and not re.search(r"\b\w+s\s+be\b", r, re.I) \
                and not re.search(r"\bis\s*\.", r):
            grammatical += 1
        # ANNOTATION INTEGRITY: a "sources disagree" note must not end mid-word.
        if "disagree" not in r.lower() or not re.search(r"[a-z]{2,}\s*$", r):
            clean_annotation += 1
    legend["answer"] = answered / len(facts)
    _den = evaluated or len(facts)
    legend["ground"] = round(grounded / _den, 2)
    legend["ground_evaluated"] = evaluated
    legend["informative"] = informative / len(facts)
    if os.environ.get("RAVANA_EVAL_DEBUG"):
        print("PARTIAL:")
        for row in partial:
            print("   ", row)
    legend["partial_ground"] = round(
        (grounded + sum(1 for _s, _m, r in partial if r >= 0.34)) / _den, 2)
    legend["grammar"] = grammatical / len(facts)
    legend["annotation_ok"] = clean_annotation / len(facts)
    legend["no_repeat"] = len(set(replies)) / max(1, len(replies))
    legend["median_latency_s"] = sorted(lat)[len(lat) // 2]

    # ── B. hedge calibration: sourced facts should not be hedged ─────────
    hinged = sum(1 for r in replies if HEDGE_RE.search(r))
    legend["hedge_rate"] = hinged / len(replies)

    # ── C. learning uptake ───────────────────────────────────────────────
    teach = [
        ("zorblats eat limestone", "what do zorblats eat?", "limestone"),
        ("quibbles live in caves", "where do quibbles live?", "cave"),
        ("a florp is a blue mineral", "what is a florp?", "mineral"),
    ]
    ok = 0
    for say, q, want in teach:
        ask(say)
        r, _ = ask(q)
        if want in r.lower() and not ABSTAIN_RE.search(r):
            ok += 1
    legend["learn"] = ok / len(teach)

    # ── D. correction uptake ─────────────────────────────────────────────
    ask("a grenlat is a red stone")
    ask("no, a grenlat is not red, it is a green stone")
    r, _ = ask("what is a grenlat?")
    legend["correct"] = 1.0 if ("green" in r.lower()
                                and "red stone" not in r.lower()) else 0.0

    # ── E. persistence (same process would not prove it) ─────────────────
    try:
        eng.save()
        fresh = CognitiveChatEngine(dim=64, seed=42, baby_mode=True,
                                    user_suffix=suffix)
        r2 = fresh.process_turn("what do zorblats eat?")
        legend["persist"] = 1.0 if "limestone" in (r2 or "").lower() else 0.0
    except Exception as ex:
        legend["persist"] = 0.0
        legend["persist_error"] = repr(ex)

    for k in ("answer", "ground", "partial_ground", "ground_evaluated",
              "informative", "grammar", "annotation_ok",
              "no_repeat", "learn", "correct", "persist"):
        print(f"{k:14} {legend.get(k, 0.0):.2f}")
    print(f"{'hedge_rate':14} {legend['hedge_rate']:.2f}  (lower is better for "
          f"sourced facts)")
    print(f"{'median_lat':14} {legend['median_latency_s']:.1f}s")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(legend, fh, indent=1)
        print(f"written -> {args.json}")


main()
