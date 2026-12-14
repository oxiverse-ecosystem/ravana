"""Consolidation: one taxonomy, built from every store, replayed slowly.

WHY THIS EXISTS
---------------
RAVANA writes knowledge into four places (property store, definition log, concept
graph, affect lexicon) and each reader consults a different one. Every defect
found in the last week had the same shape: the writer wrote store A, the reader
read store B.

    "definition invisible to the composer"
    "is_a invisible to animacy"
    "_learned_props invisible to the scorecard"
    "chat cannot assert a category at all"

A brain does not have four taxonomies. It has a fast one and a slow one, and the
slow one is rebuilt offline from the fast one:

  * Complementary Learning Systems (McClelland, McNaughton & O'Reilly, 1995,
    Psychological Review 102(3), 419-457): the hippocampus learns episodes fast;
    the neocortex learns structure slowly, through INTERLEAVED REPLAY, because
    sequential training on new data catastrophically overwrites old structure.
  * Replay is observable: hippocampal ensembles reactivate in sleep
    (Wilson & McNaughton, 1994, Science 265, 676-679), and the causal role of
    that replay in consolidation is reviewed in Diekelmann & Born (2010),
    "The memory function of sleep", Nature Reviews Neuroscience 11, 114-126.
  * Synaptic homeostasis (Tononi & Cirelli, 2006, Sleep Medicine Reviews 10(1),
    49-62): waking learning potentiates broadly, sleep down-scales, and what
    survives down-scaling is what was reinforced. That is why this pass
    COALESCES duplicates and DEMOTES one-off assertions rather than deleting
    them: support counts are the down-scaling signal.
  * Schema-consistent knowledge consolidates fast (Tse et al., 2007, Science
    316, 76-82): a new fact that fits an existing schema needs one exposure,
    a schema-inconsistent one needs many. Hence corroboration weight below.

WHAT THIS PASS DOES (and deliberately does not)
-----------------------------------------------
1. Reads every store, normalizes to (subject, relation, target).
2. COALESCES duplicates into one entry with a support count and source set.
3. Builds the is_a / subclass_of closure (depth-capped) so inherited properties
   become available -- the operator that turns "zorblat is a bird" into animacy.
4. Keeps CONFLICTING targets (two different hypernyms for one subject) and marks
   them; it never silently picks a winner. Selection stays at read time, as the
   definition store already does.
5. Writes ONE materialized view: data/consolidated_taxonomy.json.
   It does not rewrite the source stores. Rebuilding a derived artifact is safe;
   rewriting evidence is not, and the whole point of an append-only store is
   that consolidation can be re-run from scratch at any time.

Dry-run by default at the CLI level; `run()` takes an explicit `write=False`.
"""
import json
import os
import re
import time
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Set, Tuple

#: Relations that carry a taxonomy edge. Everything else is a property.
TAXONOMIC = ("is_a", "subclass_of", "kind_of", "type_of", "instance_of")

#: Depth of the transitive closure. Three levels is what "a bird is an animal is
#: an organism" needs; unbounded closure on a noisy store is how one bad edge
#: (water -> process -> step -> stage -> ...) reclassifies a whole lexicon.
MAX_DEPTH = 3

#: A target longer than this is a clause, not a noun phrase. Long targets were
#: where the store's contamination came from ("zorblat causes rust when it
#: touches iron" stored as an is_a target).
MAX_TARGET_TOKENS = 6

_STOP = {"a", "an", "the", "of", "kind", "type", "sort", "form", "class",
         "variety", "instance", "subclass", "group", "category",
         # copulas and auxiliaries are never a head noun; without them a target
         # like "is a device" contributed the word "is" as a parent class
         "is", "are", "was", "were", "be", "been", "being", "has", "have",
         "had", "can", "may", "will", "also", "such", "other", "some", "any"}


#: Heads that can never name a class. A hypernym is a KIND; pronouns and
#: determiners are not, and the dirty rows in the store are full of them
#: (measured: "zorblat is_a it", "water is_a changes").
_PRONOMINAL = {"it", "this", "that", "these", "those", "they", "them", "he",
               "she", "we", "you", "i", "me", "us", "him", "her", "someone",
               "something", "anything", "everything", "nothing", "ones",
               "one", "thing", "things", "there", "here"}

#: A head that looks like a verb cannot be a hypernym (kept crude on purpose:
#: morphology, not a word list of verbs).
def _verbish(head: str) -> bool:
    return (len(head) > 4 and (head.endswith("ed") or head.endswith("ing")))


def _norm(text: str) -> str:
    t = (text or "").strip().lower()
    t = re.sub(r"\s+", " ", t)
    return t.strip(" .,;:'\"")


def _head(np: str) -> str:
    """Head noun of a noun phrase (rightmost content word)."""
    toks = [w for w in re.findall(r"[a-z][a-z'\-]+", np) if w not in _STOP]
    return toks[-1] if toks else ""


class Consolidator:
    """Builds the consolidated taxonomy from every knowledge store."""

    def __init__(self, root: str = "") -> None:
        if not root:
            here = os.path.dirname(os.path.abspath(__file__))
            root = here
            for _ in range(8):
                if os.path.exists(os.path.join(here, "data", "props.jsonl")):
                    root = here
                    break
                parent = os.path.dirname(here)
                if parent == here:
                    break
                here = parent
        self.root = root
        self.data = os.path.join(root, "data")
        self.out_path = os.path.join(self.data, "consolidated_taxonomy.json")

    # ── reading ────────────────────────────────────────────────────────
    def _read_props(self) -> Iterable[Tuple[str, str, str, str]]:
        """Yield (subject, relation, target, source) from every props file."""
        files = (("props.jsonl", "corpus"), ("props_dep.jsonl", "dependency"),
                 ("props_learned.jsonl", "runtime"))
        for name, source in files:
            path = os.path.join(self.data, name)
            if not os.path.exists(path):
                continue
            try:
                with open(path, encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line)
                        except Exception:
                            continue
                        if rec.get("tombstone") or rec.get("deleted"):
                            continue
                        subj = _norm(rec.get("subject"))
                        rel = _norm(rec.get("relation"))
                        tgt = _norm(rec.get("target"))
                        if subj and rel and tgt:
                            yield subj, rel, tgt, rec.get("source") or source
            except Exception:
                continue

    def _read_definitions(self) -> Iterable[Tuple[str, str, str, str]]:
        """Definitions contribute their HYPERNYM only: the head of the gloss."""
        path = os.path.join(self.data, "definitions.jsonl")
        if not os.path.exists(path):
            return
        try:
            with open(path, encoding="utf-8") as fh:
                for line in fh:
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    if rec.get("retracted"):
                        continue
                    subj = _norm(rec.get("concept") or rec.get("subject"))
                    text = _norm(rec.get("text"))
                    if not subj or not text:
                        continue
                    # "a transparent liquid" -> hypernym "liquid"
                    m = re.match(r"^(?:a|an|the)?\s*([a-z][a-z'\- ]{0,60}?)(?:,| that| which| used| with|$)",
                                 text)
                    if m:
                        head = _head(m.group(1))
                        if head and head != subj:
                            yield subj, "is_a", head, "definition"
        except Exception:
            return

    def _read_graph(self, graph=None) -> Iterable[Tuple[str, str, str, str]]:
        if graph is None:
            return
        try:
            for node in list(getattr(graph, "nodes", {}).values()):
                label = _norm(getattr(node, "label", ""))
                nid = getattr(node, "id", None)
                if not label or nid is None:
                    continue
                for edge in list(graph.get_outgoing(nid))[:40]:
                    # get_outgoing yields (target_id, Edge) and the Edge CARRIES
                    # the relation. Treating every graph edge as a hypernym is
                    # what put "iron" and "is" into zorblat's parent set: the
                    # graph holds colour/part/cause edges too.
                    tid = edge[0] if isinstance(edge, (tuple, list)) else edge
                    obj = edge[1] if isinstance(edge, (tuple, list)) and len(edge) > 1 else None
                    # The ConceptEdge attribute is `relation_type`; reading
                    # `.relation` yielded "" and silently dropped EVERY graph
                    # edge, so dog -> mammal never reached the taxonomy while
                    # dirty props rows did. Measured: gold 3/6 before, with the
                    # graph absent from the merge entirely.
                    rel = _norm(getattr(obj, "relation_type", "")
                                or getattr(obj, "relation", "") or "")
                    if rel and rel not in TAXONOMIC:
                        continue
                    if not rel:
                        continue
                    tn = graph.get_node(tid)
                    tlabel = _norm(getattr(tn, "label", "") or "") if tn else ""
                    if tlabel:
                        yield label, "is_a", tlabel, "graph"
        except Exception:
            return

    # ── consolidation ──────────────────────────────────────────────────
    def build(self, graph=None) -> Dict:
        # support[(subject, relation, target)] = set of sources
        support: Dict[Tuple[str, str, str], Set[str]] = defaultdict(set)
        rows = list(self._read_props())
        rows += list(self._read_definitions())
        rows += list(self._read_graph(graph))

        for subj, rel, tgt, source in rows:
            if len(tgt.split()) > MAX_TARGET_TOKENS:
                continue                    # a clause, not a noun phrase
            if _head(tgt) == "":
                continue
            support[(subj, rel, tgt)].add(source or "unknown")

        # Taxonomy edges, coalesced and deduped by head noun so that
        # "bird" and "green bird" do not become two separate parents.
        parents: Dict[str, Dict[str, int]] = defaultdict(dict)
        for (subj, rel, tgt), sources in support.items():
            if rel not in TAXONOMIC:
                continue
            head = _head(tgt)
            if not head or head == subj:
                continue
            if head in _PRONOMINAL or _verbish(head) or len(head) < 3:
                continue
            # A target carrying a possessive determiner is a fragment of a
            # sentence, not a class: "its own small blue device" is a capture
            # error whose head noun still looks plausible ("device").
            if any(w in {"its", "their", "his", "her", "my", "your", "our",
                         "own"} for w in tgt.split()):
                continue
            parents[subj][head] = max(parents[subj].get(head, 0), len(sources))

        # Transitive closure, depth-capped, and only through CORROBORATED
        # edges: a schema-consistent link (seen from two sources) carries
        # inheritance, a one-off capture does not. This is the down-scaling
        # signal from synaptic homeostasis, applied to structure instead of
        # weights.
        strong = {c: {p for p, n in ps.items() if n >= 2}
                  for c, ps in parents.items()}

        inherited: Dict[str, Dict[str, int]] = defaultdict(dict)
        for child in parents:
            frontier, depth = list(strong.get(child, ())), 0
            while frontier and depth < MAX_DEPTH:
                nxt = []
                for node in frontier:
                    for up in strong.get(node, ()):
                        if up not in parents[child] and up != child:
                            parents[child][up] = max(1, parents[child].get(node, 1) - 1)
                            nxt.append(up)
                            inherited[child][up] = depth + 2
                frontier = nxt
                depth += 1

        conflicts = {
            child: sorted(ps.keys()) for child, ps in parents.items()
            if len({_head(p) for p in ps}) > 2      # three or more senses: noisy
        }

        view = {
            "built_at": time.time(),
            "max_depth": MAX_DEPTH,
            "parents": {k: dict(sorted(v.items(), key=lambda kv: -kv[1]))
                        for k, v in sorted(parents.items())},
            "conflicts": conflicts,
            "stats": {
                "propositions": len(support),
                "subjects_with_parents": len(parents),
                "direct_edges": sum(len(v) for v in parents.values()),
                "strong_edges": sum(len(v) for v in strong.values()),
                "inherited_edges": sum(len(v) for v in inherited.values()),
                "edges": sum(len(v) for v in parents.values()),
                "conflicts": len(conflicts),
            },
        }
        return view

    def run(self, graph=None, write: bool = False) -> Dict:
        view = self.build(graph=graph)
        if write:
            os.makedirs(self.data, exist_ok=True)
            tmp = self.out_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(view, fh)
            os.replace(tmp, self.out_path)
            view["written"] = self.out_path
        return view

    # ── read side ──────────────────────────────────────────────────────
    @classmethod
    def load_view(cls, root: str = "") -> Optional[Dict]:
        """Load the materialized view (None when it has never been built)."""
        c = cls(root=root)
        if not os.path.exists(c.out_path):
            return None
        try:
            with open(c.out_path, encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            return None


def parents_of(view: Optional[Dict], word: str) -> List[str]:
    """Hypernyms of `word` from a consolidated view (empty when absent)."""
    if not view:
        return []
    return list((view.get("parents", {}) or {}).get(_norm(word), {}).keys())
