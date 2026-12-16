"""Fourth route for why-relevance: definition-mediated event matching.

Three routes already failed (documented in docs/research/RELEVANCE_GATE_PREREG.md):
vector similarity on any answer word (0.63 bad vs 0.62/0.60 good), the effect-clause
verb (0.47 vs 0.49), and a structural subject-in-effect rule that accepted a
different non-answer.

This one uses the system's OWN knowledge instead of geometry: `flood` has a stored
definition whose head is "overflow", so an answer that says "rivers overflow" is
about the event in the system's own vocabulary. Measured here before any wiring,
against the pre-registered cases plus the P5 sentence that killed the last rule.
"""
import os, re, sys, tempfile

ROOT = r"C:\Users\Likhith\Documents\projects\ravana"
sys.path.insert(0, os.path.join(ROOT, "ravana", "src"))
sys.path.insert(0, os.path.join(ROOT, "ravana-v2", "src"))
sys.path.insert(0, os.path.join(ROOT, "ravana_ml", "src"))
os.environ["RAVANA_DATA_DIR"] = tempfile.mkdtemp(prefix="ravana_rel4_")

from ravana.chat.engine import CognitiveChatEngine

eng = CognitiveChatEngine(dim=64, seed=42, baby_mode=True, user_suffix="_rel4")

_EFFECT_AFTER = re.compile(
    r"\b(?:causes?|caused|makes?|made|leads?\s+to|led\s+to|results?\s+in|so\s+that)\b", re.I)
_EFFECT_BEFORE = re.compile(r"\b(?:because(?:\s+of)?|due\s+to|since|owing\s+to)\b", re.I)
_STOP = {"the", "a", "an", "of", "in", "on", "for", "and", "or", "to", "by", "is",
         "are", "was", "were", "that", "which", "it", "its", "as", "with", "from"}


def def_head(term: str) -> str:
    """The head of the term's own stored definition ('flood' -> 'overflow')."""
    d = (getattr(eng, "_definitions", {}) or {}).get((term or "").lower(), "") or ""
    m = re.search(r"\b(?:is|are)\s+(?:a|an|the)\s+([a-z][a-z'-]+)", d, re.I)
    if m:
        return m.group(1).lower()
    m = re.search(r"\b(?:is|are)\s+([a-z][a-z'-]+)", d, re.I)
    return m.group(1).lower() if m else ""


def effect_clauses(sent: str):
    """The clause that carries the EFFECT, per connective direction."""
    out = []
    for m in _EFFECT_AFTER.finditer(sent):
        out.append(sent[m.end():])
    for m in _EFFECT_BEFORE.finditer(sent):
        out.append(sent[:m.start()])
    return out


def _stem(w: str) -> str:
    w = w.lower()
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[:-len(suf)]
    return w


def relevant(answer: str, event: str) -> bool:
    bridges = {event.lower()}
    h = def_head(event)
    if h:
        bridges.add(h)
    for sent in re.split(r"(?<=[.!?])\s+", answer or ""):
        for eff in effect_clauses(sent):
            toks = {_stem(w) for w in re.findall(r"[A-Za-z][A-Za-z'-]+", eff)}
            if toks & {_stem(b) for b in bridges}:
                return True
    return False


CASES = [
    ("why do rivers flood?",
     "Drainage divides keep rivers separated from other courses of water and causes upstream water within the confines of the divide to fall into the downhill stream.",
     False, "P1 subject-only -> refuse"),
    ("why do rivers flood?",
     "Heavy rainfall makes rivers overflow their banks and cover the surrounding land.",
     True, "P2 paraphrase -> accept"),
    ("why does ice melt?", "Heat makes ice turn to water.", True, "P4 -> accept"),
    ("why do rivers flood?",
     "Decreased snowfall from climate change has resulted in less water available for rivers during the summer.",
     False, "P5 the rule-killer -> refuse"),
    ("why do rivers flood?",
     "Flooding happens because heavy rain falls on saturated ground for days.",
     True, "flood in effect? (before-cue carries the effect) -> accept"),
]

ok = 0
for q, cand, want, label in CASES:
    _q = re.sub(r"^why\s+(?:do|does|did|is|are|was|were)\s+", "", q.lower())
    ev = [w for w in re.findall(r"[a-z][a-z'-]+", _q) if w not in _STOP]
    event = ev[-1] if ev else ""
    got = relevant(cand, event)
    ok += (got == want)
    print(f"{'OK ' if got == want else 'BAD'} event={event:7s} bridges={sorted({event, def_head(event)} - {''})} got={got!s:5s} want={want!s:5s} | {label}")
print(f"\n{ok}/{len(CASES)}")
